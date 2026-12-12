# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fetch_remote_and_wait re-sends a metadata request that has had no reply.

NIXL's socket metadata exchange drops a request whose connection attempt fails
(one lost TCP SYN is enough), so a request can go unanswered forever.
"""

import logging
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modelexpress import nixl_transfer
from modelexpress.nixl_transfer import NixlTransferManager


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class LossyAgent:
    """Loses the first ``lost`` requests; answers later ones ``reply_delay``
    seconds after they are sent."""

    def __init__(self, clock, lost=0, reply_delay=0.0):
        self.clock = clock
        self.lost = lost
        self.reply_delay = reply_delay
        self.fetches = []
        self.replies = []

    def fetch_remote_metadata(self, name, address, port):
        self.fetches.append((name, address, port, self.clock.now))
        if len(self.fetches) > self.lost:
            self.replies.append(self.clock.now + self.reply_delay)

    def check_remote_metadata(self, name):
        return any(self.clock.now >= t for t in self.replies)


@pytest.fixture
def clock():
    fake = FakeClock()
    with patch.object(
        nixl_transfer, "time", SimpleNamespace(perf_counter=fake.perf_counter, sleep=fake.sleep)
    ):
        yield fake


def _manager(agent):
    manager = NixlTransferManager(agent_name="target", device_id=0)
    manager._agent = agent
    return manager


def test_answered_request_is_not_resent(clock):
    agent = LossyAgent(clock, reply_delay=0.5)
    manager = _manager(agent)

    manager.fetch_remote_and_wait("source", "192.0.2.10", 5555)

    assert len(agent.fetches) == 1
    assert manager._remote_agents == {"source": ("192.0.2.10", 5555)}


def test_lost_request_is_resent_after_the_interval(clock, caplog):
    agent = LossyAgent(clock, lost=1)
    manager = _manager(agent)
    start = clock.now

    with caplog.at_level(logging.INFO, logger=nixl_transfer.logger.name):
        manager.fetch_remote_and_wait("source", "192.0.2.10", 5555)

    sent = [t - start for *_, t in agent.fetches]
    assert len(sent) == 2
    assert sent[1] == pytest.approx(nixl_transfer.METADATA_REFETCH_INTERVAL_SECONDS, abs=0.02)
    assert manager._remote_agents == {"source": ("192.0.2.10", 5555)}
    assert "sending request 2" in caplog.text
    assert "2 requests" in caplog.text


def test_several_lost_requests(clock):
    agent = LossyAgent(clock, lost=3)
    manager = _manager(agent)

    manager.fetch_remote_and_wait(
        "source", "192.0.2.10", 5555, refetch_interval_seconds=2.0
    )

    assert len(agent.fetches) == 4
    assert manager._remote_agents == {"source": ("192.0.2.10", 5555)}


def test_slow_reply_stops_polling_once_loaded(clock):
    """A reply slower than the interval draws a second request; whichever reply
    lands first ends the wait."""
    agent = LossyAgent(clock, reply_delay=7.0)
    manager = _manager(agent)
    start = clock.now

    manager.fetch_remote_and_wait(
        "source", "192.0.2.10", 5555, refetch_interval_seconds=5.0
    )

    assert len(agent.fetches) == 2
    assert clock.now - start == pytest.approx(7.0, abs=0.02)


def test_timeout_reports_the_requests_sent(clock):
    agent = LossyAgent(clock, lost=100)
    manager = _manager(agent)

    with pytest.raises(
        TimeoutError,
        match=r"Timed out waiting for remote metadata from source at "
        r"192\.0\.2\.10:5555 \(3 request\(s\) in 12\.0s\)",
    ):
        manager.fetch_remote_and_wait(
            "source",
            "192.0.2.10",
            5555,
            timeout_seconds=12.0,
            refetch_interval_seconds=5.0,
        )

    assert len(agent.fetches) == 3
    assert manager._remote_agents == {}


def test_resent_requests_reuse_the_resolved_address(clock):
    agent = LossyAgent(clock, lost=2)
    manager = _manager(agent)
    answers = [
        (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("192.0.2.10", 5555))
    ]

    with patch("socket.getaddrinfo", return_value=answers) as resolve:
        manager.fetch_remote_and_wait(
            "source", "source.example.test", 5555, refetch_interval_seconds=1.0
        )

    resolve.assert_called_once()
    assert {(name, address, port) for name, address, port, _ in agent.fetches} == {
        ("source", "192.0.2.10", 5555)
    }


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan")])
def test_interval_must_be_positive(clock, interval):
    agent = LossyAgent(clock)
    manager = _manager(agent)

    with pytest.raises(ValueError, match="refetch_interval_seconds must be positive"):
        manager.fetch_remote_and_wait(
            "source", "192.0.2.10", 5555, refetch_interval_seconds=interval
        )

    assert agent.fetches == []
