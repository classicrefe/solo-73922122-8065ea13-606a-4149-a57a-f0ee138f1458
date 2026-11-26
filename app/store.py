"""Thread-safe in-memory store and transactional closure evaluation.

Concurrency model
-----------------
Route calculation is a pure read-only computation on an immutable snapshot, so
check-ins calculate their continuation route *outside* the global state lock.
The actual state transition is a short critical section that re-validates the
operation at its **effective commit time**:

* a report minute older than the latest effective report is rejected (409);
* a completed order rejects further reports;
* a reset invalidates every in-flight operation via an epoch plus object
  identity token, so a reused order number can never receive a stale report;
* if points/passages/closures changed while routing, the route is recomputed
  against the arrangement that is effective at commit time.

Reads return deep copies taken under the lock, so ``latest_report``,
``current_route`` and ``route_history`` observed in one response can never be
torn across two updates.
"""

from __future__ import annotations

import threading
from typing import Any

from . import routing
from .models import (
    CheckIn,
    CheckInCreate,
    Closure,
    ClosureCreate,
    GuideOrder,
    GuideOrderCreate,
    Passage,
    PassageCreate,
    Point,
    PointCreate,
    Route,
    RouteSnapshot,
)


def find_route(*args: Any, **kwargs: Any) -> Route:
    """Stable seam for route calculation.

    Routing is pure and delegates to :func:`app.routing.find_route`. Keeping
    this wrapper in the store namespace means tests/ops may intercept routing
    either by patching ``app.store.find_route`` (the usage site) or
    ``app.routing.find_route``.
    """

    return routing.find_route(*args, **kwargs)


class StoreError(Exception):
    """Base class for store-level errors."""


class NotFoundError(StoreError):
    pass


class DuplicateError(StoreError):
    pass


class ConflictError(StoreError):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        # Optional machine-readable code / extra payload. The default response
        # body stays ``{"detail": message}`` for plain conflicts.
        self.code = code
        self.details = details or {}


class OrderNotIssuedError(StoreError):
    def __init__(self, route: Route):
        self.route = route
        super().__init__(route.reason or "route is not feasible")


class ClosureBlockedError(StoreError):
    def __init__(self, candidate: Closure, blocked: list[tuple[GuideOrder, Route]]):
        self.candidate = candidate
        self.blocked = blocked
        ids = ", ".join(order.id for order, _ in blocked)
        super().__init__(f"proposed closure blocks orders: {ids}")


class Store:
    def __init__(self) -> None:
        # RLock so locked methods can call other locked helpers freely.
        self._lock = threading.RLock()
        # Bumped on every reset; invalidates in-flight check-in commits.
        self._epoch = 0
        # Bumped whenever routing input (points/passages/closures) changes.
        self._routing_revision = 0
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._epoch += 1
            self._routing_revision += 1
            self.points: dict[str, Point] = {}
            self.passages: dict[str, Passage] = {}
            self.closures: dict[str, Closure] = {}
            self.orders: dict[str, GuideOrder] = {}
            self._counters: dict[str, int] = {
                "point": 0,
                "passage": 0,
                "closure": 0,
                "order": 0,
            }

    @staticmethod
    def _copy(model: Any) -> Any:
        """Return an isolated snapshot of a pydantic model."""

        return model.model_copy(deep=True)

    def _routing_snapshot_locked(self) -> dict[str, Any]:
        """Deep-copied routing inputs plus their current revision."""

        return {
            "points": [point.model_copy(deep=True) for point in self.points.values()],
            "passages": [
                passage.model_copy(deep=True) for passage in self.passages.values()
            ],
            "closures": [
                closure.model_copy(deep=True) for closure in self.closures.values()
            ],
            "revision": self._routing_revision,
        }

    def _find_order_locked(self, identifier: str) -> GuideOrder:
        try:
            return self.orders[identifier]
        except KeyError:
            pass
        for order in self.orders.values():
            if order.order_no == identifier:
                return order
        raise NotFoundError(f"guide order not found: {identifier}")

    def _next_id(self, kind: str, prefix: str) -> str:
        self._counters[kind] += 1
        return f"{prefix}-{self._counters[kind]:04d}"

    # ---------- points and passages ----------

    def list_points(self) -> list[Point]:
        with self._lock:
            return [point.model_copy(deep=True) for point in self.points.values()]

    def get_point(self, identifier: str) -> Point:
        with self._lock:
            if identifier in self.points:
                return self.points[identifier].model_copy(deep=True)
            for point in self.points.values():
                if point.name == identifier:
                    return point.model_copy(deep=True)
            raise NotFoundError(f"point not found: {identifier}")

    def create_point(self, payload: PointCreate) -> Point:
        with self._lock:
            point_id = payload.id or self._next_id("point", "PT")
            if point_id in self.points:
                raise DuplicateError(f"point already exists: {point_id}")
            point = Point(
                id=point_id,
                name=payload.name or point_id,
                can_wait=payload.can_wait,
            )
            self.points[point_id] = point
            self._routing_revision += 1
            return point.model_copy(deep=True)

    def _ensure_wait_point(self, value: Any) -> str:
        if isinstance(value, PointCreate):
            payload = value
        elif isinstance(value, dict):
            payload = PointCreate.model_validate(value)
        else:
            point_id = str(value)
            existing = self.points.get(point_id)
            if existing is not None:
                existing.can_wait = True
                return point_id
            payload = PointCreate(id=point_id, name=point_id, can_wait=True)

        point_id = payload.id or self._next_id("point", "PT")
        payload.id = point_id
        payload.can_wait = True
        if point_id in self.points:
            self.points[point_id].can_wait = True
            if payload.name:
                self.points[point_id].name = payload.name
        else:
            self.create_point(payload)
        return point_id

    def list_passages(self) -> list[Passage]:
        with self._lock:
            return [
                passage.model_copy(deep=True)
                for passage in self.passages.values()
            ]

    def get_passage(self, identifier: str) -> Passage:
        with self._lock:
            if identifier in self.passages:
                return self.passages[identifier].model_copy(deep=True)
            for passage in self.passages.values():
                if passage.name == identifier:
                    return passage.model_copy(deep=True)
            raise NotFoundError(f"passage not found: {identifier}")

    def create_passage(self, payload: PassageCreate) -> Passage:
        with self._lock:
            passage_id = payload.id or self._next_id("passage", "PS")
            if passage_id in self.passages:
                raise DuplicateError(f"passage already exists: {passage_id}")

            from_point = self.get_point(payload.from_point_id)
            to_point = self.get_point(payload.to_point_id)

            wait_ids: list[str] = []
            for value in list(payload.wait_point_ids) + list(payload.wait_points):
                wait_id = self._ensure_wait_point(value)
                if wait_id not in wait_ids:
                    wait_ids.append(wait_id)

            token = (payload.direction or "forward").strip().lower()
            both_tokens = {
                "both",
                "bidirectional",
                "two_way",
                "two-way",
                "双向",
                "往返",
            }
            reverse_tokens = {"reverse", "backward", "backwards", "反向", "逆向"}
            if payload.bidirectional or token in both_tokens:
                direction = "both"
                bidirectional = True
            elif token in reverse_tokens:
                direction = "reverse"
                bidirectional = False
            else:
                direction = "forward"
                bidirectional = False

            known_tokens = both_tokens | reverse_tokens | {
                "forward",
                "one_way",
                "one-way",
                "单向",
                "正向",
            }
            label = payload.direction_label
            if label is None and token not in known_tokens:
                label = payload.direction

            passage = Passage(
                id=passage_id,
                name=payload.name,
                from_point_id=from_point.id,
                to_point_id=to_point.id,
                minutes=payload.minutes,
                bidirectional=bidirectional,
                direction=direction,
                direction_label=label,
                wait_point_ids=wait_ids,
            )
            self.passages[passage_id] = passage
            self._routing_revision += 1
            return passage.model_copy(deep=True)

    # ---------- closures ----------

    def list_closures(self) -> list[Closure]:
        with self._lock:
            return [
                closure.model_copy(deep=True)
                for closure in self.closures.values()
            ]

    def get_closure(self, closure_id: str) -> Closure:
        with self._lock:
            try:
                return self.closures[closure_id].model_copy(deep=True)
            except KeyError as exc:
                raise NotFoundError(f"closure not found: {closure_id}") from exc

    def _evaluate_closure_locked(
        self, payload: ClosureCreate
    ) -> tuple[
        Closure,
        list[tuple[GuideOrder, Route]],
        dict[str, Route],
        list[Closure],
    ]:
        passage = self.get_passage(payload.passage_id)
        candidate = Closure(
            id="CL-PENDING",
            passage_id=passage.id,
            start_minute=payload.start_minute,
            end_minute=payload.end_minute,
            reason=payload.reason,
        )

        blocked: list[tuple[GuideOrder, Route]] = []
        feasible_routes: dict[str, Route] = {}
        for order in self.orders.values():
            if order.status == "completed":
                continue

            report = order.latest_report
            if report is None:
                source_point = order.start_point_id
                source_minute = order.departure_minute
            else:
                source_point = report.point_id
                source_minute = report.minute

            route = find_route(
                points=list(self.points.values()),
                passages=list(self.passages.values()),
                closures=list(self.closures.values()),
                start_point_id=source_point,
                start_minute=source_minute,
                destination_point_id=order.destination_point_id,
                deadline_minute=order.deadline_minute,
                extra_closure=candidate,
            )
            if not route.found:
                # Copy now: the error may be rendered after the lock is
                # released while check-ins continue to mutate live orders.
                blocked.append((order.model_copy(deep=True), route))
            else:
                feasible_routes[order.id] = route

        return candidate, blocked, feasible_routes, self.list_closures()

    def evaluate_closure(
        self, payload: ClosureCreate
    ) -> tuple[
        Closure,
        list[tuple[GuideOrder, Route]],
        dict[str, Route],
        list[Closure],
    ]:
        """Dry-run a proposed closure without changing state."""
        with self._lock:
            return self._evaluate_closure_locked(payload)

    def propose_closure(
        self, payload: ClosureCreate
    ) -> tuple[Closure, list[GuideOrder]]:
        """Atomically validate and apply a closure.

        The candidate is evaluated against every non-completed order using its
        latest report. If any order cannot arrive by its deadline, nothing is
        inserted and existing closures/routes are left untouched.
        """
        with self._lock:
            candidate, blocked, feasible_routes, _ = (
                self._evaluate_closure_locked(payload)
            )
            if blocked:
                raise ClosureBlockedError(candidate, blocked)

            closure_id = self._next_id("closure", "CL")
            closure = candidate.model_copy(update={"id": closure_id})
            self.closures[closure_id] = closure
            # Routing input changed; in-flight check-ins must recompute with
            # this closure once they try to commit.
            self._routing_revision += 1

            rerouted: list[GuideOrder] = []
            for order_id, route in feasible_routes.items():
                order = self.orders[order_id]
                order.current_route = route
                order.feasible = True
                order.on_time = route.on_time
                event_minute = (
                    order.latest_report.minute
                    if order.latest_report is not None
                    else order.departure_minute
                )
                order.route_history.append(
                    RouteSnapshot(
                        event="closure_reroute",
                        minute=event_minute,
                        closure_id=closure.id,
                        route=route,
                    )
                )
                rerouted.append(order.model_copy(deep=True))

            return closure.model_copy(deep=True), rerouted

    # ---------- guide orders ----------

    def list_orders(self, status: str | None = None) -> list[GuideOrder]:
        with self._lock:
            orders = list(self.orders.values())
            if status:
                orders = [order for order in orders if order.status == status]
            return [order.model_copy(deep=True) for order in orders]

    def get_order(self, identifier: str) -> GuideOrder:
        with self._lock:
            return self._find_order_locked(identifier).model_copy(deep=True)

    def create_order(self, payload: GuideOrderCreate) -> GuideOrder:
        with self._lock:
            start = self.get_point(payload.start_point_id)
            destination = self.get_point(payload.destination_point_id)

            route = find_route(
                points=list(self.points.values()),
                passages=list(self.passages.values()),
                closures=list(self.closures.values()),
                start_point_id=start.id,
                start_minute=payload.departure_minute,
                destination_point_id=destination.id,
                deadline_minute=payload.deadline_minute,
            )
            if not route.found:
                raise OrderNotIssuedError(route)

            order_id = self._next_id("order", "GD")
            order = GuideOrder(
                id=order_id,
                order_no=order_id,
                start_point_id=start.id,
                departure_minute=payload.departure_minute,
                destination_point_id=destination.id,
                deadline_minute=payload.deadline_minute,
                tourist_name=payload.tourist_name,
                note=payload.note,
                status="issued",
                feasible=True,
                on_time=True,
                issued_route=route,
                current_route=route,
                route_history=[
                    RouteSnapshot(
                        event="issued",
                        minute=payload.departure_minute,
                        route=route,
                    )
                ],
            )
            self.orders[order_id] = order
            return order.model_copy(deep=True)

    @staticmethod
    def _effective_minute_locked(order: GuideOrder) -> int:
        """Minute that orders report sequencing against."""

        if order.latest_report is not None:
            return order.latest_report.minute
        return order.departure_minute

    def _check_report_minute_locked(
        self, order: GuideOrder, minute: int
    ) -> None:
        """Apply the monotonic-minute reporting rule.

        A report at an equal minute is accepted (matching the original
        rule, which only rejects strictly older minutes).
        """

        earliest_minute = self._effective_minute_locked(order)
        if minute < earliest_minute:
            raise ConflictError(
                f"check-in minute {minute} is earlier than latest known minute "
                f"{earliest_minute}",
                code="stale_check_in",
                details={
                    "order_id": order.id,
                    "latest_known_minute": earliest_minute,
                    "rejected_minute": minute,
                },
            )

    def _commit_check_in_locked(
        self,
        order: GuideOrder,
        payload: CheckInCreate,
        point_id: str,
        route: Route,
    ) -> None:
        """Append report + aggregate + history as one atomic update."""

        report = CheckIn(
            point_id=point_id,
            minute=payload.minute,
            note=payload.note,
            reporter=payload.reporter,
        )
        order.check_ins.append(report)
        order.latest_report = report

        if point_id == order.destination_point_id:
            order.status = "completed"
            order.completion_minute = payload.minute
            order.feasible = True
            order.on_time = payload.minute <= order.deadline_minute
            terminal_route = Route(
                found=True,
                start_point_id=point_id,
                start_minute=payload.minute,
                destination_point_id=point_id,
                deadline_minute=order.deadline_minute,
                arrival_minute=payload.minute,
                on_time=order.on_time,
                reason="completed",
            )
            order.current_route = terminal_route
            order.route_history.append(
                RouteSnapshot(
                    event="completed",
                    minute=payload.minute,
                    route=terminal_route,
                )
            )
            return

        order.status = "in_transit"
        order.current_route = route
        order.feasible = route.found
        order.on_time = route.on_time if route.found else False
        order.route_history.append(
            RouteSnapshot(event="check_in", minute=payload.minute, route=route)
        )

    def check_in(self, order_identifier: str, payload: CheckInCreate) -> GuideOrder:
        """Register a report and replan from it.

        The endpoint/interface is unchanged. Routing runs on a snapshot
        *without* holding the global lock so reports for different orders do
        not block each other. Correctness is enforced again at commit time:

        * the store epoch/order identity must match (reset safety);
        * the order must still be active;
        * the report minute must not predate the latest effective report, so a
          later-minute report that committed first causes the older in-flight
          report to be rejected;
        * the routing revision must match the snapshot; otherwise the route is
          recomputed using the closures/points/passages effective at commit.
        """

        # Phase 1 - resolve and take a routing snapshot under the lock.
        with self._lock:
            order = self._find_order_locked(order_identifier)
            order_id = order.id
            if order.status == "completed":
                raise ConflictError(f"order is already completed: {order.id}")

            point = self.get_point(payload.point_id)
            point_id = point.id

            # Fast rejection for the ordinary sequential stale case. The
            # authoritative check is repeated at commit time.
            self._check_report_minute_locked(order, payload.minute)

            epoch = self._epoch
            order_ref = order
            destination_point_id = order.destination_point_id
            deadline_minute = order.deadline_minute
            revision = self._routing_revision
            snapshot = self._routing_snapshot_locked()

        # Phase 2 - pure route calculation with no global lock held.
        route = find_route(
            points=snapshot["points"],
            passages=snapshot["passages"],
            closures=snapshot["closures"],
            start_point_id=point_id,
            start_minute=payload.minute,
            destination_point_id=destination_point_id,
            deadline_minute=deadline_minute,
        )

        # Phase 3 - validate at effective time and atomically commit.
        while True:
            with self._lock:
                live_order = self.orders.get(order_id)

                # Reset invalidates this pending report. Object identity is the
                # real token: after a reset a reused order number points at a
                # brand-new object, never at ``order_ref``.
                if live_order is not order_ref or self._epoch != epoch:
                    if live_order is None:
                        raise NotFoundError(
                            f"guide order not found: {order_id} "
                            "(service state was reset before the check-in took effect)"
                        )
                    raise ConflictError(
                        f"check-in for guide order {order_id} was returned without "
                        "taking effect: the service state was reset and the order "
                        "number now identifies a different order; submit the report "
                        "against the current order",
                        code="order_state_expired",
                        details={
                            "order_id": order_id,
                            "reason": "order_number_reused_after_reset",
                            "rejected_minute": payload.minute,
                        },
                    )

                if live_order.status == "completed":
                    raise ConflictError(
                        f"order is already completed: {live_order.id}",
                        code="order_completed",
                    )

                # Out-of-order race: a later-minute report may have become
                # effective while this one was calculating. Reject the older
                # report instead of rolling the aggregate backwards.
                self._check_report_minute_locked(live_order, payload.minute)

                if self._routing_revision != revision:
                    # Closures/points/passages changed while calculating:
                    # recompute against the arrangement effective right now.
                    revision = self._routing_revision
                    snapshot = self._routing_snapshot_locked()
                else:
                    self._commit_check_in_locked(
                        live_order, payload, point_id, route
                    )
                    return live_order.model_copy(deep=True)

            # Recompute outside the lock, then re-validate/commit.
            route = find_route(
                points=snapshot["points"],
                passages=snapshot["passages"],
                closures=snapshot["closures"],
                start_point_id=point_id,
                start_minute=payload.minute,
                destination_point_id=destination_point_id,
                deadline_minute=deadline_minute,
            )


store = Store()
