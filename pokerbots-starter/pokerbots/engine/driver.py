"""Plays one hand by asking bot processes for decisions.

Shared by the event server, the upload smoke test, and local_match.py.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Callable, Protocol

from .table import Hand


class Seat(Protocol):
    """Anything that can answer for a seat (BotProcess satisfies this)."""
    alive: bool

    def notify(self, msg: dict) -> None: ...
    async def request(self, msg: dict, timeout: float) -> tuple[dict | None, float, str]: ...


async def play_hand(
    hand: Hand,
    seats: list[Seat | None],
    time_limit: float = 1.0,
    action_delay: float = 0.0,
    hand_numbers: list[int] | None = None,
    on_action: Callable[[Hand, dict, str, float], None] | None = None,
    parameters: list[dict] | None = None,
    decision_context: dict | None = None,
    decision_seconds: list[float] | None = None,
    pacing_budget: Callable[[], float | None] | None = None,
) -> dict:
    """Run `hand` to completion. `seats[i]` answers for hand.players[i]
    (None = auto check/fold). Returns hand.result."""
    limit_ms = int(time_limit * 1000)

    def extra(i):
        d = {"time_limit_ms": limit_ms}
        if hand_numbers is not None:
            d["hand_number"] = hand_numbers[i]
        d["parameters"] = parameters[i] if parameters is not None else {}
        return d

    for i, s in enumerate(seats):
        if s is not None and s.alive:
            s.notify({"type": "hand_start", "state": {**hand.view(i), **extra(i)}})

    while (req := hand.request()) is not None:
        seat = seats[req.idx]
        started = time.monotonic()
        status, ms, reply = "auto", 0.0, None
        if seat is not None:
            state = {**hand.view(req.idx, req), **extra(req.idx)}
            kind = "discard" if req.kind == "discard" else "act"
            reply, ms, status = await seat.request({"type": kind, "state": state}, time_limit)
        if decision_seconds:
            delay = random.uniform(*decision_seconds) - (time.monotonic() - started)
            budget = pacing_budget() if pacing_budget else None
            if budget is not None:
                delay = min(delay, budget)
            if delay > 0:
                await asyncio.sleep(delay)
        if reply is None:
            action, source = hand.default_action(req), ("timeout" if status == "timeout" else
                                                         "auto" if status == "auto" else status)
        else:
            action, source = reply, "bot"
        if decision_context is not None:
            decision_context[len(hand.history)] = {
                "status": status, "latency_ms": ms if seat is not None else None,
                "pot_before": hand.pot, "to_call": req.to_call,
            }
        rec = hand.act(req.idx, action, source)
        if on_action is not None:
            on_action(hand, rec, status, ms)
        if action_delay and not decision_seconds:
            await asyncio.sleep(action_delay)

    for i, s in enumerate(seats):
        if s is not None and s.alive:
            s.notify({"type": "hand_end", "result": hand.result_for(i)})
    return hand.result
