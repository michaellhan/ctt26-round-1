"""One hand of poker as a pure, synchronous state machine.

The driver loop is:

    hand = Hand(...)
    while (req := hand.request()) is not None:
        action = <ask the bot in seat req.idx, with a deadline>
        hand.act(req.idx, action)
    hand.result  # chip deltas, showdown, pots

Nothing here does I/O or knows about timeouts; that keeps every betting
rule unit-testable. `act` never raises on bad bot input: an illegal action
is coerced (bad raise size -> clamped; impossible action -> check or fold)
and the coercion is recorded in the history.

Raise amounts are "raise TO": the total a player has put in on this street
after the raise, matching `min_raise_to` / `max_raise_to` in the state a
bot receives.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..cards import fmt, fmt_many, is_red, parse
from ..evaluator import describe
from .variants import Variant

STREET_CARDS = {"flop": 3, "turn": 1, "river": 1, "river2": 1}


@dataclass
class Player:
    team_id: str
    name: str
    stack: int
    hole: list[int] = field(default_factory=list)
    bet: int = 0          # chips put in on the current street
    committed: int = 0    # chips put in this hand
    folded: bool = False
    all_in: bool = False
    discarded: int | None = None

    @property
    def live(self) -> bool:
        """Still contesting the pot."""
        return not self.folded

    @property
    def can_act(self) -> bool:
        return not self.folded and not self.all_in


@dataclass
class Request:
    idx: int
    kind: str                 # "act" | "discard"
    legal: list[str]
    to_call: int = 0
    min_raise_to: int = 0
    max_raise_to: int = 0


class Hand:
    def __init__(
        self,
        hand_id: str,
        variant: Variant,
        players: list[Player],
        button: int,
        small_blind: int,
        big_blind: int,
        rng: random.Random | None = None,
        deck: list[int] | None = None,
    ):
        if len(players) < 2:
            raise ValueError("need at least two players")
        self.hand_id = hand_id
        self.variant = variant
        self.players = players
        self.n = len(players)
        self.button = button % self.n
        self.sb = small_blind
        self.bb = big_blind
        self.rng = rng or random.Random()
        if deck is None:
            deck = variant.deck()
            self.rng.shuffle(deck)
        self.deck = list(deck)  # dealt from the end
        self.board: list[int] = []
        self.street = "preflop"
        self.history: list[dict] = []
        self.current_bet = 0
        self.min_inc = big_blind
        self.pending: list[int] = []          # betting order still to act
        self.restricted: set[int] = set()     # may call/fold but not re-raise
        self.acted_since_full: set[int] = set()
        self.discard_pending: list[int] = []
        self.pot_collected = 0
        self.over = False
        self.result: dict | None = None
        self._start()

    # ------------------------------------------------------------------ setup
    def _deal(self) -> int:
        return self.deck.pop()

    def _order_from(self, start: int) -> list[int]:
        return [(start + k) % self.n for k in range(self.n)]

    def _post(self, idx: int, amount: int, label: str) -> None:
        p = self.players[idx]
        amt = min(amount, p.stack)
        p.stack -= amt
        p.bet += amt
        p.committed += amt
        if p.stack == 0:
            p.all_in = True
        self.history.append({"street": "preflop", "seat": idx, "team_id": p.team_id,
                             "action": label, "amount": amt})

    def _start(self) -> None:
        if self.n == 2:
            sb_idx, bb_idx = self.button, (self.button + 1) % 2
            first = self.button
        else:
            sb_idx, bb_idx = (self.button + 1) % self.n, (self.button + 2) % self.n
            first = (self.button + 3) % self.n
        self.sb_idx, self.bb_idx = sb_idx, bb_idx
        self._post(sb_idx, self.sb, "small_blind")
        self._post(bb_idx, self.bb, "big_blind")
        self.current_bet = max(p.bet for p in self.players)
        for _ in range(self.variant.hole_cards):
            for idx in self._order_from(sb_idx):
                self.players[idx].hole.append(self._deal())
        self.pending = [i for i in self._order_from(first) if self.players[i].can_act]
        self._trim_pending()
        self._advance()

    def _trim_pending(self) -> None:
        # A lone player who already matches the bet has nobody to bet against.
        if len(self.pending) == 1:
            p = self.players[self.pending[0]]
            others_can_act = any(q.can_act for i, q in enumerate(self.players) if i != self.pending[0])
            if p.bet >= self.current_bet and not others_can_act:
                self.pending = []

    # ------------------------------------------------------------- inspection
    @property
    def pot(self) -> int:
        return sum(p.committed for p in self.players)

    def live_count(self) -> int:
        return sum(1 for p in self.players if p.live)

    def request(self) -> Request | None:
        if self.over:
            return None
        if self.discard_pending:
            idx = self.discard_pending[0]
            return Request(idx, "discard", ["discard"])
        idx = self.pending[0]
        p = self.players[idx]
        to_call = min(self.current_bet - p.bet, p.stack)
        legal = []
        if to_call > 0:
            legal += ["fold", "call"]
        else:
            legal += ["check"]
        min_to = max_to = 0
        if idx not in self.restricted and p.stack > to_call:
            others_can_respond = any(q.can_act for i, q in enumerate(self.players) if i != idx)
            if others_can_respond:
                all_in_to = p.bet + p.stack
                max_to = all_in_to
                if self.variant.pot_limit:
                    call_amt = self.current_bet - p.bet
                    pot_after_call = self.pot + call_amt
                    max_to = min(all_in_to, self.current_bet + pot_after_call)
                min_to = min(self.current_bet + self.min_inc, all_in_to)
                if max_to < min_to:
                    max_to = min_to
                legal.append("raise")
        return Request(idx, "act", legal, to_call, min_to, max_to)

    def view(self, idx: int, req: Request | None = None) -> dict:
        """Everything player `idx` is allowed to know, as JSON-able data."""
        me = self.players[idx]
        out = {
            "hand_id": self.hand_id,
            "variant": self.variant.key,
            "rules": self.variant.rules(),
            "street": self.street,
            "board": fmt_many(self.board),
            "hole": fmt_many(me.hole),
            "me": idx,
            "button": self.button,
            "small_blind": self.sb,
            "big_blind": self.bb,
            "pot": self.pot,
            "current_bet": self.current_bet,
            "players": [
                {
                    "seat": i,
                    "team_id": p.team_id,
                    "name": p.name,
                    "stack": p.stack,
                    "bet": p.bet,
                    "committed": p.committed,
                    "folded": p.folded,
                    "all_in": p.all_in,
                }
                for i, p in enumerate(self.players)
            ],
            "history": list(self.history),
        }
        if req is not None:
            out.update({
                "legal": req.legal,
                "to_call": req.to_call,
                "min_raise_to": req.min_raise_to,
                "max_raise_to": req.max_raise_to,
            })
        return out

    def public_view(self, show_hole: bool) -> dict:
        req = None if self.over else self.request()
        return {
            "hand_id": self.hand_id,
            "variant": self.variant.key,
            "variant_name": self.variant.name,
            "street": self.street,
            "board": fmt_many(self.board),
            "pot": self.pot,
            "button": self.button,
            "to_act": req.idx if req else None,
            "players": [
                {
                    "team_id": p.team_id,
                    "stack": p.stack,
                    "bet": p.bet,
                    "folded": p.folded,
                    "all_in": p.all_in,
                    "hole": fmt_many(p.hole) if show_hole else None,
                }
                for p in self.players
            ],
            "last_action": self.history[-1] if self.history else None,
        }

    # ---------------------------------------------------------------- actions
    def default_action(self, req: Request) -> dict:
        """What a player does on timeout / error: check if free, else fold."""
        if req.kind == "discard":
            return {"discard": fmt(self.players[req.idx].hole[-1])}
        return {"action": "check" if "check" in req.legal else "fold"}

    def act(self, idx: int, action: dict | None, source: str = "bot") -> dict:
        """Apply `action` for player `idx`. Returns the history record."""
        req = self.request()
        if req is None or req.idx != idx:
            raise RuntimeError("not this player's turn")
        if not isinstance(action, dict):
            action = self.default_action(req)
            source = source if source != "bot" else "invalid"
        if req.kind == "discard":
            rec = self._discard(idx, action, source)
        else:
            rec = self._bet_action(idx, req, action, source)
        self._advance()
        return rec

    def _discard(self, idx: int, action: dict, source: str) -> dict:
        p = self.players[idx]
        card = None
        try:
            card = parse(action.get("discard"))
        except Exception:
            card = None
        if card not in p.hole:
            card = p.hole[-1]
            if source == "bot":
                source = "invalid"
        p.hole.remove(card)
        p.discarded = card
        self.discard_pending.pop(0)
        rec = {"street": self.street, "seat": idx, "team_id": p.team_id,
               "action": "discard", "amount": 0}
        if source != "bot":
            rec["source"] = source
        self.history.append(rec)
        return rec

    def _bet_action(self, idx: int, req: Request, action: dict, source: str) -> dict:
        p = self.players[idx]
        kind = str(action.get("action", "")).lower()
        amount = action.get("amount")
        coerced = False

        if kind == "fold" and "fold" not in req.legal:
            kind, coerced = "check", True      # never fold when checking is free
        if kind == "check" and "check" not in req.legal:
            kind, coerced = "fold", True
        if kind == "call" and "call" not in req.legal:
            kind, coerced = "check", True
        if kind in ("bet", "raise", "all_in"):
            if "raise" not in req.legal:
                kind, coerced = ("call" if "call" in req.legal else "check"), True
            else:
                if kind == "all_in":
                    amount = req.max_raise_to
                try:
                    amount = int(amount)
                except (TypeError, ValueError):
                    amount = req.min_raise_to
                    coerced = True
                if amount < req.min_raise_to:
                    amount, coerced = req.min_raise_to, True
                elif amount > req.max_raise_to:
                    amount, coerced = req.max_raise_to, True
                kind = "raise"
        if kind not in ("fold", "check", "call", "raise"):
            kind = "check" if "check" in req.legal else "fold"
            coerced = True

        if coerced and source == "bot":
            source = "coerced"

        put_in = 0
        if kind == "fold":
            p.folded = True
            self.pending.pop(0)
        elif kind == "check":
            self.pending.pop(0)
        elif kind == "call":
            put_in = min(self.current_bet - p.bet, p.stack)
            self._put(p, put_in)
            self.pending.pop(0)
        else:  # raise to `amount`
            put_in = amount - p.bet
            self._put(p, put_in)
            increment = p.bet - self.current_bet
            full = increment >= self.min_inc
            self.current_bet = p.bet
            if full:
                self.min_inc = increment
                self.restricted = set()
                self.acted_since_full = set()
            else:
                # Incomplete all-in raise: anyone who already acted since the
                # last full raise may only call or fold.
                self.restricted = set(self.acted_since_full) - {idx}
            self.pending = [i for i in self._order_from(idx + 1)
                            if i != idx and self.players[i].can_act]
        self.acted_since_full.add(idx)

        rec = {"street": self.street, "seat": idx, "team_id": p.team_id,
               "action": kind, "amount": p.bet if kind == "raise" else put_in}
        if source != "bot":
            rec["source"] = source
        self.history.append(rec)
        return rec

    def _put(self, p: Player, amt: int) -> None:
        amt = max(0, min(amt, p.stack))
        p.stack -= amt
        p.bet += amt
        p.committed += amt
        if p.stack == 0:
            p.all_in = True

    # -------------------------------------------------------------- streets
    def _next_street(self) -> str | None:
        if self.street == "preflop":
            return "flop"
        if self.street == "flop":
            return "turn"
        if self.street == "turn":
            return "river"
        if self.street == "river" and self.variant.red_river and is_red(self.board[-1]):
            return "river2"
        return None

    def _advance(self) -> None:
        while not self.over:
            if self.live_count() == 1:
                self._finish(showdown=False)
                return
            if self.discard_pending or self.pending:
                return
            # betting round complete
            for p in self.players:
                p.bet = 0
            self.current_bet = 0
            self.min_inc = self.bb
            self.restricted = set()
            self.acted_since_full = set()
            nxt = self._next_street()
            if nxt is None:
                self._finish(showdown=True)
                return
            self.street = nxt
            for _ in range(STREET_CARDS[nxt]):
                self.board.append(self._deal())
            start = (self.button + 1) % self.n
            if nxt == "flop" and self.variant.discard_after_flop:
                self.discard_pending = [i for i in self._order_from(start) if self.players[i].live]
            self.pending = [i for i in self._order_from(start) if self.players[i].can_act]
            if len(self.pending) == 1:
                self.pending = []

    # ------------------------------------------------------------ settlement
    def _finish(self, showdown: bool) -> None:
        self.over = True
        self.pending = []
        self.discard_pending = []
        n = self.n
        committed = [p.committed for p in self.players]
        winnings = [0] * n
        values: dict[int, int] = {}
        if showdown:
            for i, p in enumerate(self.players):
                if p.live:
                    values[i] = self.variant.evaluate(p.hole, self.board)

        # Build side pots from contribution levels.
        levels = sorted({c for c in committed if c > 0})
        pots: list[tuple[int, list[int]]] = []
        prev = 0
        for lvl in levels:
            amount = sum(min(c, lvl) - min(c, prev) for c in committed)
            eligible = [i for i in range(n) if self.players[i].live and committed[i] >= lvl]
            if not eligible:  # everyone at this level folded: goes to the previous pot's players
                eligible = pots[-1][1] if pots else [i for i in range(n) if self.players[i].live]
            if pots and pots[-1][1] == eligible:
                pots[-1] = (pots[-1][0] + amount, eligible)
            else:
                pots.append((amount, eligible))
            prev = lvl

        pot_records = []
        order = self._order_from(self.button + 1)
        for amount, eligible in pots:
            if len(eligible) == 1:
                winners = eligible
            else:
                best = max(values[i] for i in eligible)
                winners = [i for i in eligible if values[i] == best]
            share, rem = divmod(amount, len(winners))
            for w in winners:
                winnings[w] += share
            for i in order:  # odd chips go left of the button first
                if rem == 0:
                    break
                if i in winners:
                    winnings[i] += 1
                    rem -= 1
            pot_records.append({"amount": amount, "eligible": eligible, "winners": winners})

        for i, p in enumerate(self.players):
            p.stack += winnings[i]

        short = self.variant.short_deck
        self.result = {
            "hand_id": self.hand_id,
            "variant": self.variant.key,
            "board": fmt_many(self.board),
            "showdown": showdown,
            "pots": pot_records,
            "players": [
                {
                    "seat": i,
                    "team_id": p.team_id,
                    "delta": winnings[i] - committed[i],
                    "won": winnings[i],
                    "committed": committed[i],
                    "stack": p.stack,
                    "folded": p.folded,
                    "shown": fmt_many(p.hole) if (showdown and p.live) else None,
                    "hand_name": describe(values[i], short) if i in values else None,
                }
                for i, p in enumerate(self.players)
            ],
            "history": self.history,
        }

    def result_for(self, idx: int) -> dict:
        """The result as player `idx` may see it (own cards + showdown cards)."""
        r = dict(self.result or {})
        r["players"] = [dict(p) for p in r.get("players", [])]
        r["hole"] = fmt_many(self.players[idx].hole)
        r["me"] = idx
        return r
