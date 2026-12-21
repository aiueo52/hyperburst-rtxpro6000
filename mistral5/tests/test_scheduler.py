"""Device-free native C++20 continuous-batching scheduler tests on CPU."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
from socket import socketpair
from threading import Event

import pytest


@pytest.fixture(autouse=True)
def unpause(host_scheduler):
    yield
    host_scheduler.resume()


@pytest.mark.parametrize("capacity", [1, 2, 8, 16, 32, 64])
def test_arrival_and_exit_during_batch(host_scheduler, capacity):
    s = host_scheduler.Engine(capacity)
    host_scheduler.pause()
    first = s.submit([101], max_new_tokens=7)
    host_scheduler.await_batch()
    assert first.next(timeout_ms=0) is None
    rest = [s.submit([k + 200], max_new_tokens=k % 9 + 1) for k in range(67)]
    host_scheduler.resume()
    for k, ticket in reversed(list(enumerate(rest))):
        d = ticket.collect()
        assert d.finished and d.tokens == [k + 200] * (k % 9 + 1)
        assert d.proposed == 3 * d.rounds == 3 * len(d.tokens) and d.accepted == 0
        assert ticket.next() is None
        with pytest.raises(RuntimeError):
            ticket.collect()
    assert first.collect().tokens == [101] * 7
    s.close()
    stats = s.stats()
    assert stats["scheduler_peak_batch"] == capacity
    assert stats["scheduler_submitted"] == stats["scheduler_completed"] == stats["releases"] == 68
    assert not stats["scheduler_active"] and not stats["scheduler_fatal"]


def test_admission_reservations_and_shutdown(host_scheduler):
    s = host_scheduler.Engine(capacity=4, page_count=4)
    host_scheduler.pause()
    first = s.submit([100] * 100, max_new_tokens=9)
    host_scheduler.await_batch()
    long = s.submit([200] * 192, max_new_tokens=2)
    rest = [s.submit([v], max_new_tokens=2) for v in range(300, 311)]
    with pytest.raises(ValueError, match="page budget"):
        s.submit([100] * 256, max_new_tokens=1)
    host_scheduler.resume()
    assert first.collect().tokens == [100] * 9
    assert long.collect().tokens == [200] * 2
    assert [t.collect().tokens for t in rest] == [[v, v] for v in range(300, 311)]
    s.close()
    assert s.stats()["peak_pages"] == 4
    assert s.stats()["live_pages"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        s.submit([200], max_new_tokens=2)
    s.close()


def test_cancel_and_backpressure(host_scheduler):
    s = host_scheduler.Engine(capacity=1)
    host_scheduler.pause()
    current = s.submit([100])
    host_scheduler.await_batch()
    waiting = [s.submit([101]) for _ in range(68)]
    with pytest.raises(host_scheduler.Overloaded):
        s.submit([102])
    assert current.cancel() and not current.cancel()
    with pytest.raises(host_scheduler.Cancelled):
        current.next()
    assert waiting[0].cancel()
    replacement = s.submit([102])
    assert replacement.cancel()
    del waiting[1:]
    gc.collect()
    host_scheduler.resume()
    with pytest.raises(host_scheduler.Cancelled):
        waiting[0].collect()
    s.close()
    assert not s.stats()["scheduler_waiting"] and not s.stats()["live_pages"]
    assert s.stats()["scheduler_cancelled"] == s.stats()["scheduler_submitted"] == 70


def test_gil_released_during_collect_and_concurrent_shutdown(host_scheduler):
    s = host_scheduler.Engine(2)
    host_scheduler.pause()
    t = s.submit([102])
    host_scheduler.await_batch()
    started = Event()

    def close():
        started.set()
        s.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        wait = pool.submit(t.collect)
        closer = pool.submit(close)
        started.wait(4)
        also = pool.submit(s.close)
        assert not wait.done() and not closer.done()
        host_scheduler.resume()
        closer.result(5)
        also.result(5)
        with pytest.raises(host_scheduler.Cancelled):
            wait.result(5)


def test_request_and_config_validation_and_disconnect(host_scheduler):
    for kwargs in (
        dict(capacity=0),
        dict(capacity=65),
        dict(rounds=17),
        dict(tree_width=3),
        dict(tree_width=13),
        dict(page_count=0),
        dict(prefill_chunk=257),
    ):
        with pytest.raises(ValueError):
            host_scheduler.Engine(**kwargs)
    s = host_scheduler.Engine(tree_width=12)
    for prompt in ([], [262144], [-3, 1], [1, 10, 12]):
        with pytest.raises(ValueError):
            s.submit(prompt)
    for kwargs in (
        dict(temperature=math.inf),
        dict(temperature=math.nan),
        dict(top_p=0),
        dict(top_p=1.2),
        dict(min_p=-1),
        dict(min_p=math.nan),
        dict(eos_token=-3),
        dict(max_new_tokens=0),
        dict(max_new_tokens=1 << 20),
    ):
        with pytest.raises(ValueError):
            s.submit([100], **kwargs)
    image = s.submit(
        [100, 3, 10], image_positions=[2], image_bf16=b"\x80\x3f" * 3072, max_new_tokens=1
    )
    assert image.collect().tokens == [100]
    s.close()

    s2 = host_scheduler.Engine(1)
    host_scheduler.pause()
    t = s2.submit([1100])
    host_scheduler.await_batch()
    left, right = socketpair()
    with left, right:
        assert t.next(timeout_ms=3, disconnect_fd=left.fileno()) is None
        right.close()
        with pytest.raises(host_scheduler.Cancelled):
            t.collect(disconnect_fd=left.fileno())
    host_scheduler.resume()
    s2.close()
    assert not s2.stats()["live_pages"]
