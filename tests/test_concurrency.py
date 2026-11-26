"""Concurrency / interleaving tests for guide-order check-ins.

These tests force deterministic interleavings by blocking the routing seam
(``app.store.find_route``) from inside a monkeypatched wrapper. They verify:

* reports for different orders never block each other;
* a later-minute report can commit first and the older in-flight report is
  rejected at its effective commit time;
* reads always see latest_report/current_route/history from one update;
* a closure interleaving with a calculating check-in causes the committed
  continuation route to follow the closures effective at commit time;
* closure checks still cover every active order;
* reset invalidates pending reports even when GD-0001 is reissued.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.store import store
import app.store as store_mod


@pytest.fixture
def client():
    store.reset()
    with TestClient(app) as test_client:
        yield test_client


def make_chain(client: TestClient, prefix: str = "") -> None:
    client.post("/api/points", json={"id": f"{prefix}a"})
    client.post("/api/points", json={"id": f"{prefix}b", "can_wait": True})
    client.post("/api/points", json={"id": f"{prefix}c"})
    response = client.post(
        "/api/passages",
        json={
            "id": f"{prefix}ab",
            "from_point_id": f"{prefix}a",
            "to_point_id": f"{prefix}b",
            "minutes": 3,
        },
    )
    assert response.status_code == 200, response.text
    response = client.post(
        "/api/passages",
        json={
            "id": f"{prefix}bc",
            "from_point_id": f"{prefix}b",
            "to_point_id": f"{prefix}c",
            "minutes": 4,
        },
    )
    assert response.status_code == 200, response.text


def issue(
    client: TestClient,
    prefix: str = "",
    deadline: int = 30,
    destination: str | None = None,
) -> str:
    response = client.post(
        "/api/guide-orders",
        json={
            "start_point_id": f"{prefix}a",
            "departure_minute": 0,
            "destination_point_id": destination or f"{prefix}c",
            "deadline_minute": deadline,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["id"]


def start_request(
    method: str, path: str, payload: dict[str, Any] | None = None
) -> tuple[threading.Thread, dict[str, Any]]:
    """Run one request on a private TestClient in a worker thread."""

    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            with TestClient(app) as threaded_client:
                response = getattr(threaded_client, method)(path, json=payload)
                outcome["status_code"] = response.status_code
                try:
                    outcome["body"] = response.json()
                except Exception:  # noqa: BLE001
                    outcome["body"] = response.text
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = repr(exc)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread, outcome


def wait_for(event: threading.Event, label: str) -> None:
    assert event.wait(10), f"timed out waiting for {label}"


def join(thread: threading.Thread) -> None:
    thread.join(timeout=15)
    assert not thread.is_alive(), "worker thread did not finish"


# ---------------------------------------------------------------------------
# 1. Two librarians, two orders: slow routing on one must not block the other.
# ---------------------------------------------------------------------------


def test_different_orders_check_in_independently(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_chain(client)
    slow_id = issue(client)
    fast_id = issue(client)

    real_find_route = store_mod.find_route
    slow_calculating = threading.Event()
    release_slow = threading.Event()

    def gated_find_route(**kwargs: Any):
        if (
            kwargs.get("start_point_id") == "b"
            and kwargs.get("start_minute") == 3
            and not release_slow.is_set()
        ):
            slow_calculating.set()
            release_slow.wait(timeout=10)
        return real_find_route(**kwargs)

    monkeypatch.setattr(store_mod, "find_route", gated_find_route)

    slow_thread, slow_outcome = start_request(
        "post",
        f"/api/guide-orders/{slow_id}/check-ins",
        {"point_id": "b", "minute": 3, "reporter": "馆员甲"},
    )
    wait_for(slow_calculating, "slow order route calculation")

    started = time.monotonic()
    fast_response = client.post(
        f"/api/guide-orders/{fast_id}/check-ins",
        json={"point_id": "b", "minute": 4, "reporter": "馆员乙"},
    )
    fast_elapsed = time.monotonic() - started

    assert fast_response.status_code == 200, fast_response.text
    # The global lock must not be held during route calculation. Generous
    # bound for oversubscribed CI; under the old lock-held behaviour this
    # blocks for the gate timeout (10s).
    assert fast_elapsed < 5.0, f"other order blocked for {fast_elapsed:.2f}s"
    fast_body = fast_response.json()
    assert fast_body["latest_report"]["minute"] == 4

    queried = client.get(f"/api/guide-orders/{fast_id}").json()
    assert queried["latest_report"]["minute"] == 4
    assert queried["current_route"]["start_minute"] == 4

    release_slow.set()
    join(slow_thread)
    assert slow_outcome.get("status_code") == 200, slow_outcome


# ---------------------------------------------------------------------------
# 2. Same order: later-minute report commits first; older in-flight is rejected.
# ---------------------------------------------------------------------------


def test_later_report_commits_first_older_report_is_returned(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_chain(client)
    order_id = issue(client)

    real_find_route = store_mod.find_route
    early_started = threading.Event()
    late_committed = threading.Event()

    def gated_find_route(**kwargs: Any):
        # Only the minute-3 continuation is held until minute 8 is effective.
        if kwargs.get("start_minute") == 3 and not late_committed.is_set():
            early_started.set()
            late_committed.wait(timeout=10)
        return real_find_route(**kwargs)

    monkeypatch.setattr(store_mod, "find_route", gated_find_route)

    early_thread, early_outcome = start_request(
        "post",
        f"/api/guide-orders/{order_id}/check-ins",
        {"point_id": "b", "minute": 3, "reporter": "较早报到"},
    )
    wait_for(early_started, "early report calculation")

    late_response = client.post(
        f"/api/guide-orders/{order_id}/check-ins",
        json={"point_id": "b", "minute": 8, "reporter": "较晚报"},
    )
    assert late_response.status_code == 200, late_response.text
    late_committed.set()

    join(early_thread)
    assert early_outcome.get("status_code") == 409, early_outcome
    assert early_outcome["body"]["code"] == "stale_check_in"

    order = client.get(f"/api/guide-orders/{order_id}").json()

    # latest report / current route / history all reflect the same update.
    assert order["latest_report"]["point_id"] == "b"
    assert order["latest_report"]["minute"] == 8
    assert order["current_route"]["start_point_id"] == "b"
    assert order["current_route"]["start_minute"] == 8
    assert len(order["check_ins"]) == 1
    assert order["check_ins"][0]["minute"] == 8

    check_in_snapshots = [
        snapshot
        for snapshot in order["route_history"]
        if snapshot["event"] == "check_in"
    ]
    assert len(check_in_snapshots) == 1
    assert check_in_snapshots[0]["minute"] == 8
    assert check_in_snapshots[0]["route"]["start_minute"] == 8
    assert order["current_route"]["arrival_minute"] == (
        check_in_snapshots[0]["route"]["arrival_minute"]
    )


# ---------------------------------------------------------------------------
# 3. Reads never observe a torn update under concurrent equal-minute reports.
# ---------------------------------------------------------------------------


def test_concurrent_reports_and_reads_stay_atomic(client: TestClient) -> None:
    make_chain(client)
    order_id = issue(client)

    errors: list[str] = []
    stop_readers = threading.Event()

    def report(index: int) -> int:
        with TestClient(app) as threaded_client:
            response = threaded_client.post(
                f"/api/guide-orders/{order_id}/check-ins",
                json={"point_id": "b", "minute": 5, "reporter": f"r{index}"},
            )
            return response.status_code

    def read_loop() -> None:
        with TestClient(app) as read_client:
            while not stop_readers.is_set():
                body = read_client.get(f"/api/guide-orders/{order_id}").json()
                latest = body.get("latest_report")
                if latest is None:
                    continue
                route = body.get("current_route") or {}
                if route.get("start_minute") != latest["minute"]:
                    errors.append("route/latest_report mismatch")
                check_in_history = [
                    s for s in body.get("route_history", []) if s["event"] == "check_in"
                ]
                if check_in_history and check_in_history[-1]["minute"] != latest["minute"]:
                    errors.append("history/latest_report mismatch")

    reader_threads = [threading.Thread(target=read_loop, daemon=True) for _ in range(3)]
    for thread in reader_threads:
        thread.start()

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(report, range(8)))

    stop_readers.set()
    for thread in reader_threads:
        thread.join(timeout=5)

    assert statuses == [200] * 8
    assert errors == []

    order = client.get(f"/api/guide-orders/{order_id}").json()
    assert len(order["check_ins"]) == 8
    assert order["latest_report"]["minute"] == 5
    assert order["current_route"]["start_minute"] == 5


# ---------------------------------------------------------------------------
# 4. Closure interleaving: continuation follows closures effective at commit.
# ---------------------------------------------------------------------------


def test_checkin_replans_against_closure_that_lands_during_calculation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fast direct corridor b->d (2 min) vs slower east detour (5+5).
    for point_id in ("a", "b", "e", "d"):
        assert client.post("/api/points", json={"id": point_id}).status_code == 200
    for passage_id, src, dst, minutes in (
        ("ab", "a", "b", 3),
        ("bd", "b", "d", 2),
        ("be", "b", "e", 5),
        ("ed", "e", "d", 5),
    ):
        response = client.post(
            "/api/passages",
            json={
                "id": passage_id,
                "from_point_id": src,
                "to_point_id": dst,
                "minutes": minutes,
            },
        )
        assert response.status_code == 200, response.text

    order_id = issue(client, deadline=40, destination="d")

    real_find_route = store_mod.find_route
    calculation_entered = threading.Event()
    allow_first_calculation_to_return = threading.Event()
    calls = {"from_b": 0}
    calls_lock = threading.Lock()

    def gated_find_route(**kwargs: Any):
        if kwargs.get("start_point_id") == "b":
            with calls_lock:
                calls["from_b"] += 1
                first = calls["from_b"] == 1
            if first:
                calculation_entered.set()
                allow_first_calculation_to_return.wait(timeout=10)
        return real_find_route(**kwargs)

    monkeypatch.setattr(store_mod, "find_route", gated_find_route)

    checkin_thread, checkin_outcome = start_request(
        "post",
        f"/api/guide-orders/{order_id}/check-ins",
        {"point_id": "b", "minute": 3},
    )
    wait_for(calculation_entered, "check-in route calculation")

    # Closure lands while the check-in is calculating without the closure.
    closure_response = client.post(
        "/api/closures",
        json={"passage_id": "bd", "start_minute": 3, "end_minute": 30},
    )
    assert closure_response.status_code == 200, closure_response.text
    assert order_id in closure_response.json()["rerouted_order_ids"]

    allow_first_calculation_to_return.set()
    join(checkin_thread)
    assert checkin_outcome.get("status_code") == 200, checkin_outcome

    body = checkin_outcome["body"]
    segment_ids = [s["passage_id"] for s in body["current_route"]["segments"]]
    assert segment_ids == ["be", "ed"]
    assert "bd" not in segment_ids

    order = client.get(f"/api/guide-orders/{order_id}").json()
    events = [snapshot["event"] for snapshot in order["route_history"]]
    assert events[-2:] == ["closure_reroute", "check_in"]
    final_segments = [
        s["passage_id"] for s in order["current_route"]["segments"]
    ]
    assert final_segments == ["be", "ed"]


# ---------------------------------------------------------------------------
# 5. Closure proposal still evaluates every active order at that moment.
# ---------------------------------------------------------------------------


def test_closure_checks_all_active_orders_including_fresh_checkin(
    client: TestClient,
) -> None:
    make_chain(client, prefix="one_")
    make_chain(client, prefix="two_")
    checked_order = issue(client, prefix="one_")
    issued_order = issue(client, prefix="two_")

    response = client.post(
        f"/api/guide-orders/{checked_order}/check-ins",
        json={"point_id": "one_b", "minute": 3},
    )
    assert response.status_code == 200

    # Completing a third order must exclude it from closure checks.
    completed_order = issue(client, prefix="one_")
    client.post(
        f"/api/guide-orders/{completed_order}/check-ins",
        json={"point_id": "one_b", "minute": 3},
    )
    done = client.post(
        f"/api/guide-orders/{completed_order}/check-ins",
        json={"point_id": "one_c", "minute": 7},
    )
    assert done.status_code == 200

    blocked = client.post(
        "/api/closures",
        json={"passage_id": "two_bc", "start_minute": 0, "end_minute": 40},
    )
    assert blocked.status_code == 409
    assert blocked.json()["blocked_order_ids"] == [issued_order]
    assert client.get("/api/closures").json() == []

    # The checked-in order on the other graph is unaffected and can be closed.
    ok = client.post(
        "/api/closures",
        json={"passage_id": "one_bc", "start_minute": 40, "end_minute": 60},
    )
    assert ok.status_code == 200, ok.text


# ---------------------------------------------------------------------------
# 6. Reset invalidates a pending report; reused GD-0001 stays untouched.
# ---------------------------------------------------------------------------


def test_pending_checkin_rejected_after_demo_reset_and_number_reuse(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_chain(client)
    old_order_id = issue(client)
    assert old_order_id == "GD-0001"

    real_find_route = store_mod.find_route
    calculating = threading.Event()
    release = threading.Event()

    def gated_find_route(**kwargs: Any):
        if kwargs.get("start_point_id") == "b" and not release.is_set():
            calculating.set()
            release.wait(timeout=10)
        return real_find_route(**kwargs)

    monkeypatch.setattr(store_mod, "find_route", gated_find_route)

    pending_thread, pending_outcome = start_request(
        "post",
        f"/api/guide-orders/GD-0001/check-ins",
        {"point_id": "b", "minute": 3, "reporter": "重置前尚在途的报到"},
    )
    wait_for(calculating, "pending check-in calculation")

    # Demo seed resets the whole store (and used to leave the pending report
    # able to land in whatever order reuses GD-0001).
    seeded = client.post("/api/demo/seed")
    assert seeded.status_code == 200, seeded.text

    reused = client.post(
        "/api/guide-orders",
        json={
            "start_point_id": "annex_gate",
            "departure_minute": 0,
            "destination_point_id": "rare_book_hall",
            "deadline_minute": 20,
        },
    )
    assert reused.status_code == 200, reused.text
    assert reused.json()["id"] == "GD-0001"

    release.set()
    join(pending_thread)

    assert pending_outcome.get("status_code") == 409, pending_outcome
    assert pending_outcome["body"]["code"] == "order_state_expired"

    new_order = client.get("/api/guide-orders/GD-0001").json()
    assert new_order["latest_report"] is None
    assert new_order["check_ins"] == []
    # The reused order is the demo one, not the old a-b-c order.
    assert new_order["start_point_id"] == "annex_gate"
    assert len(client.get("/api/guide-orders").json()) == 1


def test_pending_checkin_after_plain_reset_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_chain(client)
    issue(client)  # GD-0001

    real_find_route = store_mod.find_route
    calculating = threading.Event()
    release = threading.Event()

    def gated_find_route(**kwargs: Any):
        if kwargs.get("start_point_id") == "b" and not release.is_set():
            calculating.set()
            release.wait(timeout=10)
        return real_find_route(**kwargs)

    monkeypatch.setattr(store_mod, "find_route", gated_find_route)

    thread, outcome = start_request(
        "post",
        "/api/guide-orders/GD-0001/check-ins",
        {"point_id": "b", "minute": 3},
    )
    wait_for(calculating, "pending check-in")

    # Reset without reusing GD-0001.
    assert client.post("/api/admin/reset").status_code == 200
    release.set()
    join(thread)

    assert outcome.get("status_code") == 404, outcome
    assert client.get("/api/guide-orders/GD-0001").status_code == 404
