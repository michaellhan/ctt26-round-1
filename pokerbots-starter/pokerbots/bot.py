"""The API your bot is written against.

Subclass `Bot` and implement `get_action`. Everything else is optional.

    from pokerbots import Bot, Fold, Check, Call, Raise

    class MyBot(Bot):
        def get_action(self, state):
            if state.can_check:
                return Check()
            return Call()

Your bot object lives for a whole round (the engine keeps one process per
team), so anything you store on `self` persists across hands and tables:
opponent models, stats, caches. It is lost only if your bot crashes or is
restarted for missing the time limit three times in a row.

Time limit: 1 second per decision. A late or invalid answer is replaced by
check (if checking is free) or fold. Time spent in on_hand_start/on_hand_end
comes out of the next decision's budget, so keep those light.

`print()` goes to your bot's log (visible on your team page), not the game.
"""

from __future__ import annotations

from dataclasses import dataclass


# --------------------------------------------------------------------- actions
@dataclass(frozen=True)
class Action:
    def to_wire(self) -> dict:
        raise NotImplementedError


@dataclass(frozen=True)
class Fold(Action):
    def to_wire(self):
        return {"action": "fold"}


@dataclass(frozen=True)
class Check(Action):
    def to_wire(self):
        return {"action": "check"}


@dataclass(frozen=True)
class Call(Action):
    def to_wire(self):
        return {"action": "call"}


@dataclass(frozen=True)
class Raise(Action):
    """Raise TO `amount`: your total bet on this street after raising.

    Must be between state.min_raise_to and state.max_raise_to; anything
    outside is clamped. Also used for opening bets (to = bet size).
    """
    amount: int

    def to_wire(self):
        return {"action": "raise", "amount": int(self.amount)}


@dataclass(frozen=True)
class AllIn(Action):
    def to_wire(self):
        return {"action": "all_in"}


@dataclass(frozen=True)
class Discard(Action):
    """Crazy Pineapple only: the hole card to throw away after the flop."""
    card: str

    def to_wire(self):
        return {"discard": str(self.card)}


# ----------------------------------------------------------------------- state
class _Obj:
    def __init__(self, data: dict):
        self._data = data

    def __getattr__(self, name):
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __repr__(self):
        return f"{type(self).__name__}({self._data!r})"

    @property
    def raw(self) -> dict:
        return self._data


class PlayerInfo(_Obj):
    """seat, team_id, name, stack, bet (this street), committed (this hand),
    folded, all_in."""


class GameState(_Obj):
    """What your bot can see when it is asked to act.

    Attributes
    ----------
    hand_id, variant (key such as "nlhe", "plo"), rules (dict, see RULES.md),
    street ("preflop" | "flop" | "turn" | "river" | "river2"),
    hole (list of card strings, e.g. ["As", "Kd"]), board,
    me (your seat index), button (seat index), small_blind, big_blind,
    pot (all chips committed this hand, including this street's bets),
    current_bet (highest bet on this street),
    to_call, min_raise_to, max_raise_to, legal (list of action names),
    players (list[PlayerInfo], indexed by seat), history (list of dicts:
    street, seat, team_id, action, amount),
    hand_number (hands you have played this round), time_limit_ms,
    parameters (your live settings snapshot for this hand).
    """

    def __init__(self, data: dict):
        super().__init__(data)
        self.players = [PlayerInfo(p) for p in data.get("players", [])]

    @property
    def my_player(self) -> PlayerInfo:
        return self.players[self.me]

    @property
    def my_stack(self) -> int:
        return self.my_player.stack

    @property
    def can_check(self) -> bool:
        return "check" in self._data.get("legal", [])

    @property
    def can_raise(self) -> bool:
        return "raise" in self._data.get("legal", [])

    @property
    def opponents(self) -> list[PlayerInfo]:
        return [p for p in self.players if p.seat != self.me]

    @property
    def active_opponents(self) -> list[PlayerInfo]:
        return [p for p in self.opponents if not p.folded]

    @property
    def position(self) -> int:
        """Seats after the button (0 = button, 1 = small blind, ...)."""
        return (self.me - self.button) % len(self.players)


class HandResult(_Obj):
    """hand_id, variant, board, showdown (bool), pots, players (list of
    dicts: seat, team_id, delta, won, committed, stack, folded, shown,
    hand_name), history, hole (your cards), me."""


class RoundInfo(_Obj):
    """phase, variants (list of variant keys that may be dealt), small_blind,
    big_blind, starting_stack, max_rebuys, time_limit_ms, team_id (yours),
    teams (list of {team_id, name})."""


# ------------------------------------------------------------------------- bot
class Bot:
    def on_round_start(self, info: RoundInfo) -> None:
        """Called once when your bot is (re)started for a round."""

    def on_hand_start(self, state: GameState) -> None:
        """Called when you are dealt into a hand (no legal actions yet)."""

    def get_action(self, state: GameState) -> Action:
        """Return Fold(), Check(), Call(), Raise(to), or AllIn()."""
        raise NotImplementedError

    def get_discard(self, state: GameState) -> Discard:
        """Crazy Pineapple: choose a hole card to discard after the flop.

        The default keeps the two cards that make the best hand with the
        flop. Override it if you want something smarter.
        """
        from .helpers import best_discard
        return Discard(best_discard(state.hole, state.board))

    def on_hand_end(self, result: HandResult) -> None:
        """Called after every hand you were dealt into."""
