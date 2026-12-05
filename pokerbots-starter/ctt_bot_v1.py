"""CTT 2026 pokerbot v1: tight-aggressive value bot for 6-max 100bb NLHE.

Field is mostly equity-vs-random bots that call too wide, so: tight preflop,
bet big for value, bluff rarely, discount our equity when facing big bets.
Every decision is wrapped so it always returns a legal action.
"""
import random
import time

from pokerbots import AllIn, Bot, Call, Check, Fold, Raise
from pokerbots.helpers import best_discard, equity, pot_odds

try:
    from pokerbots import Discard
except Exception:  # pragma: no cover
    Discard = None

LIVE_PARAMETERS = {
    "tightness": {"type": "number", "label": "Preflop tightness (+ = tighter)",
                  "min": -0.08, "max": 0.08, "default": 0.0},
    "value_eq": {"type": "number", "label": "Postflop equity to bet for value",
                 "min": 0.45, "max": 0.85, "default": 0.60},
    "raise_eq": {"type": "number", "label": "Postflop equity to raise a bet",
                 "min": 0.60, "max": 0.95, "default": 0.80},
    "call_margin": {"type": "number", "label": "Extra equity needed to call",
                    "min": -0.05, "max": 0.20, "default": 0.04},
    "bet_discount": {"type": "number", "label": "Equity discount per pot-sized bet faced",
                     "min": 0.0, "max": 0.30, "default": 0.12},
    "bluff_freq": {"type": "number", "label": "Heads-up c-bet bluff frequency",
                   "min": 0.0, "max": 0.8, "default": 0.20},
    "value_size": {"type": "number", "label": "Value bet size (fraction of pot)",
                   "min": 0.3, "max": 1.5, "default": 0.75},
    "use_reads": {"type": "boolean", "label": "Adjust to opponent stats", "default": True},
}

RANKS = "23456789TJQKA"
# Heads-up preflop equity needed to open, by number of players left to act.
OPEN_EQ = {0: 0.50, 1: 0.50, 2: 0.52, 3: 0.54, 4: 0.555, 5: 0.565}


def _cls(hole):
    a, b = hole[0], hole[1]
    ra, rb = RANKS.index(a[0]), RANKS.index(b[0])
    if ra < rb:
        ra, rb = rb, ra
    if ra == rb:
        return RANKS[ra] * 2
    return RANKS[ra] + RANKS[rb] + ("s" if a[1] == b[1] else "o")


class MyBot(Bot):
    def __init__(self):
        self.pf = {}      # hand class -> heads-up equity vs random
        self.opp = {}     # team_id -> stats
        self.me_tid = None
        self.aggressor = False

    # ------------------------------------------------------------ helpers
    def P(self, state, k):
        try:
            v = (state.parameters or {}).get(k)
        except Exception:
            v = None
        return LIVE_PARAMETERS[k]["default"] if v is None else v

    def stat(self, tid):
        s = self.opp.get(tid)
        if s is None:
            s = self.opp[tid] = {"hands": 0, "vpip": 0, "pfr": 0, "agg": 0, "pas": 0}
        return s

    def loose(self, tid):
        """>0 when the player raises preflop more than a normal 18%."""
        s = self.opp.get(tid)
        if not s or s["hands"] < 8:
            return 0.0
        return max(-0.1, min(0.4, s["pfr"] / s["hands"] - 0.18))

    def pf_eq(self, hole):
        c = _cls(hole)
        e = self.pf.get(c)
        if e is None:
            e = equity(hole, (), 1, "nlhe", iterations=1200)
            self.pf[c] = e
        return e

    def raise_to(self, state, to):
        to = int(max(state.min_raise_to, min(to, state.max_raise_to)))
        # If the raise commits most of our stack, just go all in.
        if to >= 0.7 * state.max_raise_to:
            return AllIn()
        return Raise(to)

    # ------------------------------------------------------------ callbacks
    def on_round_start(self, info):
        try:
            self.me_tid = info.team_id
        except Exception:
            pass

    def on_hand_start(self, state):
        self.aggressor = False

    def on_hand_end(self, result):
        try:
            seen = set()
            for p in result.players:
                tid = p["team_id"]
                if tid == self.me_tid:
                    continue
                self.stat(tid)["hands"] += 1
                seen.add(tid)
            vp, pr = set(), set()
            for a in result.history:
                tid, act = a.get("team_id"), a.get("action")
                if tid not in seen:
                    continue
                if a.get("street") == "preflop":
                    if act in ("call", "raise", "all_in"):
                        vp.add(tid)
                    if act in ("raise", "all_in"):
                        pr.add(tid)
                else:
                    if act in ("raise", "all_in"):
                        self.stat(tid)["agg"] += 1
                    elif act == "call":
                        self.stat(tid)["pas"] += 1
            for t in vp:
                self.stat(t)["vpip"] += 1
            for t in pr:
                self.stat(t)["pfr"] += 1
        except Exception as e:
            print("on_hand_end error", e)

    def get_discard(self, state):
        return Discard(best_discard(state.hole, state.board))

    def get_action(self, state):
        try:
            if state.street == "preflop" and state.variant == "nlhe" and len(state.hole) == 2:
                return self.preflop(state)
            return self.postflop(state)
        except Exception as e:
            print("get_action error", repr(e))
            return Check() if state.can_check else Fold()

    # ------------------------------------------------------------ preflop
    def preflop(self, state):
        bb = state.big_blind
        eq = self.pf_eq(state.hole)
        tight = self.P(state, "tightness")
        reads = self.P(state, "use_reads")
        raises = [a for a in state.history if a.get("street") == "preflop"
                  and a.get("action") in ("raise", "all_in")]
        limpers = sum(1 for a in state.history if a.get("street") == "preflop"
                      and a.get("action") == "call")
        stack = state.my_stack
        me = state.players[state.me]
        eff_stack = stack + me.bet

        # players still to act after us this street
        n = len(state.players)
        live = [i for i, p in enumerate(state.players) if not p.folded and p.stack + p.bet > 0]
        acted = {a.get("seat") for a in state.history if a.get("street") == "preflop"
                 and a.get("action") not in ("small_blind", "big_blind")}
        behind = sum(1 for i in live if i != state.me and i not in acted)

        if not raises:
            thr = OPEN_EQ.get(min(behind, 5), 0.56) + tight + 0.01 * limpers
            if eq >= thr:
                self.aggressor = True
                return self.raise_to(state, int(2.5 * bb + limpers * bb))
            if state.can_check:
                return Check()
            # small blind completing / limping behind
            if state.to_call <= bb // 2 and eq >= 0.50 + tight:
                return Call()
            return Fold()

        last = raises[-1]
        rtid = last.get("team_id")
        adj = self.loose(rtid) * 0.25 if reads else 0.0
        to_call = state.to_call
        commit = to_call / max(1, eff_stack)
        in_pos = behind == 0 or state.position == 0

        if len(raises) == 1:
            if commit >= 0.3:  # facing a big shove
                return Call() if eq >= 0.62 + tight - adj else Fold()
            if eq >= 0.64 + tight - adj and state.can_raise:
                self.aggressor = True
                mult = 3.0 if in_pos else 3.6
                return self.raise_to(state, int(state.current_bet * mult + limpers * state.current_bet))
            bb_defend = state.position == 2 and to_call <= 3 * bb
            need = 0.50 if bb_defend else (0.56 if in_pos else 0.58)
            if eq >= need + tight - adj and commit <= 0.12:
                return Call()
            return Check() if state.can_check else Fold()

        # facing a 3-bet or more
        if eq >= 0.77 - adj and state.can_raise:
            self.aggressor = True
            return AllIn() if commit >= 0.2 or len(raises) >= 3 else \
                self.raise_to(state, int(state.current_bet * 2.3))
        if eq >= 0.64 - adj and commit <= 0.35:
            return Call()
        if eq >= 0.70 - adj:
            return Call()
        return Check() if state.can_check else Fold()

    # ------------------------------------------------------------ postflop
    def postflop(self, state):
        t0 = time.time()
        opps = state.active_opponents
        n = max(1, len(opps))
        iters = 120 if state.variant == "plo" else (500 if n <= 2 else 350)
        eq = equity(state.hole, state.board, n, state.variant, iterations=iters)
        pot = state.pot
        to_call = state.to_call
        stack = state.my_stack
        reads = self.P(state, "use_reads")
        value_eq = self.P(state, "value_eq")
        raise_eq = self.P(state, "raise_eq")

        if to_call <= 0:
            if eq >= value_eq and state.can_raise:
                frac = self.P(state, "value_size")
                if eq >= 0.80:
                    frac = max(frac, 1.0 if state.street == "river" else 0.85)
                self.aggressor = True
                return self.raise_to(state, state.current_bet + int(pot * frac))
            if (self.aggressor and n == 1 and state.street == "flop" and state.can_raise
                    and random.random() < self.P(state, "bluff_freq")):
                return self.raise_to(state, int(pot * 0.33))
            return Check()

        # facing a bet: discount our equity by how big the bet is
        before = max(1, pot - to_call)
        ratio = min(2.0, to_call / before)
        disc = self.P(state, "bet_discount") * ratio
        if reads:
            bettor = None
            for a in reversed(state.history):
                if a.get("action") in ("raise", "all_in"):
                    bettor = a.get("team_id")
                    break
            s = self.opp.get(bettor)
            if s and s["agg"] + s["pas"] >= 6:
                af = s["agg"] / max(1, s["agg"] + s["pas"])
                disc *= 1.3 - 0.8 * af   # maniacs: discount less; nits: more
        eq_adj = eq - disc
        need = pot_odds(to_call, pot)

        if eq_adj >= raise_eq and state.can_raise:
            self.aggressor = True
            return self.raise_to(state, int(state.current_bet * 3 + (pot - to_call) * 0.5))
        # pot committed: call off
        if stack - to_call < 0.25 * (pot + to_call) and eq_adj >= need:
            return Call()
        if eq_adj >= need + self.P(state, "call_margin"):
            return Call()
        return Fold()


