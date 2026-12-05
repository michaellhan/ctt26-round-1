"""Starter bot. Copy this file, rename the class if you like, and improve it.

Run it locally against the house bots:

    python local_match.py my_bot.py bots/house/equity_bot.py bots/house/aggro_bot.py

See RULES.md for every field on `state` and the full rules.
"""
from pokerbots import Bot, Call, Check, Fold, Raise
from pokerbots.helpers import equity, pot_odds


LIVE_PARAMETERS = {
    "raise_equity": {"label": "Minimum equity to raise", "type": "number",
                     "min": 0.50, "max": 0.95, "default": 0.65},
}


class MyBot(Bot):
    def __init__(self):
        # Anything stored on self survives across hands for the whole round.
        self.seen = {}          # team_id -> hands seen together
        self.aggression = {}    # team_id -> number of raises observed

    def on_round_start(self, info):
        print("round starting:", info.phase)

    def on_hand_end(self, result):
        for action in result.history:
            tid = action["team_id"]
            if action["action"] == "raise":
                self.aggression[tid] = self.aggression.get(tid, 0) + 1
        for p in result.players:
            self.seen[p["team_id"]] = self.seen.get(p["team_id"], 0) + 1

    def get_action(self, state):
        opponents = max(1, len(state.active_opponents))
        eq = equity(state.hole, state.board, opponents, state.variant, iterations=200)

        threshold = state.parameters.get("raise_equity", LIVE_PARAMETERS["raise_equity"]["default"])
        if state.can_raise and eq > threshold:
            half_pot = state.current_bet + state.pot // 2
            return Raise(min(max(half_pot, state.min_raise_to), state.max_raise_to))
        if state.can_check:
            return Check()
        if eq > pot_odds(state.to_call, state.pot):
            return Call()
        return Fold()
