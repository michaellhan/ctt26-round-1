"""CTT 2026 pokerbot v2 (per-opponent archetypes): tight-aggressive value bot for 6-max 100bb NLHE.

Field is mostly equity-vs-random bots that call too wide, so: tight preflop,
bet big for value, bluff rarely, discount our equity when facing big bets.
Every decision is wrapped so it always returns a legal action.
"""
import random
import time

from pokerbots import AllIn, Bot, Call, Check, Fold, Raise
from pokerbots.helpers import best_discard, equity, pot_odds
from pokerbots.cards import full_deck, parse_many
from pokerbots.evaluator import evaluate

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
                     "min": 0.0, "max": 0.30, "default": 0.08},
    "bluff_freq": {"type": "number", "label": "Heads-up c-bet bluff frequency",
                   "min": 0.0, "max": 0.8, "default": 0.20},
    "value_size": {"type": "number", "label": "Value bet size (fraction of pot)",
                   "min": 0.3, "max": 1.5, "default": 0.95},
    "range_weight": {"type": "number", "label": "How much opponents' preflop action narrows their range (0 = random)",
                     "min": 0.0, "max": 1.3, "default": 0.7},
    "use_reads": {"type": "boolean", "label": "Adjust to opponent stats", "default": True},
    # Prediction market: flip near round end when holding a position on the bot's table.
    "market_mode": {"type": "choice", "label": "Market lean: yes = build 20bb+ pots, no = keep pots small",
                    "options": ["off", "yes", "no"], "default": "off"},
    "market_open_bb": {"type": "number", "label": "Market yes: preflop open size (bb)",
                       "min": 3.0, "max": 8.0, "default": 5.0},
    "market_no_keep": {"type": "number", "label": "Market no: preflop equity to still play normally",
                       "min": 0.70, "max": 0.90, "default": 0.80},
}

MARKET_BB = 20  # market resolves YES on a contested pot of at least 20 big blinds
# Live-parameter overrides applied while a market lean is on.
MARKET_OVR = {
    "yes": {"tightness": -0.06, "call_margin": -0.02, "bluff_freq": 0.6, "value_size": 1.0},
    "no": {"tightness": 0.08, "call_margin": 0.10, "bluff_freq": 0.0, "value_eq": 0.75},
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


def _chen(c1, c2):
    """Chen preflop score for two int cards (rank = c >> 2, 2..14)."""
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 < r2:
        r1, r2 = r2, r1
    base = {14: 10, 13: 8, 12: 7, 11: 6}.get(r1, r1 / 2.0)
    if r1 == r2:
        return max(5.0, base * 2)
    sc = base + (2 if (c1 & 3) == (c2 & 3) else 0)
    gap = r1 - r2 - 1
    sc -= (0, 1, 2, 4)[gap] if gap < 3 else 5
    if gap <= 1 and r1 < 12:
        sc += 1
    return sc


CHEN = {}
for _a in full_deck():
    for _b in full_deck():
        if _a != _b:
            CHEN[(_a, _b)] = _chen(_a, _b)


def range_equity(hole, board, mins, iters, rng=random):
    """Equity vs opponents whose hands have Chen score >= mins[i]."""
    h = parse_many(hole)
    b = parse_many(board)
    known = set(h) | set(b)
    deck = [c for c in full_deck() if c not in known]
    need_b = 5 - len(b)
    won = 0.0
    for _ in range(iters):
        rng.shuffle(deck)
        fb = b + deck[:need_b]
        pos = need_b
        opp = []
        for m in mins:
            hand = None
            for _t in range(25):
                if pos + 2 > len(deck):
                    break
                x, y = deck[pos], deck[pos + 1]
                if CHEN[(x, y)] >= m:
                    hand = (x, y)
                    pos += 2
                    break
                pos += 2
            if hand is None:
                hand = (deck[pos - 2], deck[pos - 1]) if pos >= need_b + 2 else (deck[pos], deck[pos + 1])
            opp.append(hand)
        mine = evaluate(h + fb)
        tie = 0
        lost = False
        for oh in opp:
            v = evaluate(list(oh) + fb)
            if v > mine:
                lost = True
                break
            if v == mine:
                tie += 1
        if not lost:
            won += 1.0 / (tie + 1)
    return won / iters


class MyBot(Bot):
    def __init__(self):
        self.pf = {}      # hand class -> heads-up equity vs random
        self.opp = {}     # team_id -> stats
        self.me_tid = None
        self.aggressor = False
        self.reads_on = True
        self.reads_on = True
        self._ovr = {}    # market-mode overrides, set per decision

    # ------------------------------------------------------------ helpers
    def P(self, state, k):
        if k in self._ovr:
            return self._ovr[k]
        try:
            v = (state.parameters or {}).get(k)
        except Exception:
            v = None
        return LIVE_PARAMETERS[k]["default"] if v is None else v

    def stat(self, tid):
        s = self.opp.get(tid)
        if s is None:
            s = self.opp[tid] = {"hands": 0, "vpip": 0, "pfr": 0, "agg": 0, "pas": 0,
                                 "frf": 0, "frn": 0, "fbf": 0, "fbn": 0, "arch": "unknown"}
        return s

    def classify(self, s):
        """Archetype from shrunk stats (EXPLOIT_PLAYBOOK section 2)."""
        h = s["hands"]
        vpip = (s["vpip"] + 10 * 0.30) / (h + 10)
        pfr = (s["pfr"] + 10 * 0.18) / (h + 10)
        ftr = (s["frf"] + 6 * 0.55) / (s["frn"] + 6)
        ftb = (s["fbf"] + 6 * 0.45) / (s["fbn"] + 6)
        af = (s["agg"] + 4.0) / (s["pas"] + 4.0)
        if h >= 12 and s["vpip"] == 0 and s["agg"] == 0:
            return "crash"
        if h < 12:
            return "unknown"
        if vpip >= 0.45 and (pfr >= 0.30 or af >= 3.5):
            return "maniac"
        if vpip >= 0.42 and min(ftr, ftb) <= 0.32 and af <= 1.5:
            return "station"
        if vpip <= 0.15:
            return "nit"
        if s["fbn"] >= 6 and ftb >= 0.60:
            return "folder"
        if vpip >= 0.30 and pfr <= 0.08:
            return "station"
        if s["agg"] + s["pas"] >= 10 and af <= 0.7:
            return "passive"
        return "unknown"

    def arch(self, tid):
        s = self.opp.get(tid)
        return s["arch"] if s and self.reads_on else "unknown"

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

    def ranges(self, state, opps):
        """Minimum Chen score per live opponent from their preflop action."""
        pf = [a for a in state.history if a.get("street") == "preflop"]
        nraise = 0
        act = {}
        for a in pf:
            k = a.get("action")
            if k in ("raise", "all_in"):
                nraise += 1
                act[a.get("seat")] = 9 if nraise >= 2 else 7
            elif k == "call":
                act[a.get("seat")] = max(act.get(a.get("seat"), 0), 6 if nraise >= 1 else 4)
        reads = self.P(state, "use_reads")
        out = []
        for p in opps:
            seat = state.players.index(p) if p in state.players else None
            m = act.get(seat, 0)
            if reads and m:
                m -= self.loose(p.team_id) * 8  # loose raisers: wider range
                a = self.arch(p.team_id)
                if a == "maniac":
                    m *= 0.5
                elif a in ("nit", "passive"):
                    m += 2
            out.append(m * self.P(state, "range_weight"))
        return out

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
        self.reads_on = True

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
            street, raised = None, False
            for a in result.history:
                tid, act = a.get("team_id"), a.get("action")
                if a.get("street") != street:
                    street, raised = a.get("street"), False
                if tid in seen and raised and act in ("fold", "call", "raise", "all_in"):
                    st = self.stat(tid)
                    if street == "preflop":
                        st["frn"] += 1
                        st["frf"] += act == "fold"
                    else:
                        st["fbn"] += 1
                        st["fbf"] += act == "fold"
                if act in ("raise", "all_in"):
                    raised = True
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
            for t in seen:
                st = self.stat(t)
                st["arch"] = self.classify(st)
            self.nh = getattr(self, "nh", 0) + 1
            if self.nh % 20 == 0:
                rows = sorted(self.opp.items(), key=lambda kv: -kv[1]["hands"])[:15]
                print("STATS h=%d " % self.nh + " | ".join(
                    "%s:%s n%d v%d p%d a%d c%d fr%d/%d fb%d/%d" % (t, s["arch"], s["hands"], s["vpip"], s["pfr"],
                    s["agg"], s["pas"], s["frf"], s["frn"], s["fbf"], s["fbn"])
                    for t, s in rows))
        except Exception as e:
            print("on_hand_end error", e)

    def get_discard(self, state):
        return Discard(best_discard(state.hole, state.board))

    def get_action(self, state):
        mode = self.P(state, "market_mode")
        if mode not in MARKET_OVR:
            return self.base_action(state)
        self._ovr = MARKET_OVR[mode]
        try:
            act = self.base_action(state)
        finally:
            self._ovr = {}
        try:
            return self.market_adjust(state, act, mode)
        except Exception as e:
            print("market_adjust error", repr(e))
            return act

    def market_adjust(self, state, act, mode):
        bb = state.big_blind
        pot = state.pot
        target = MARKET_BB * bb
        pre = state.street == "preflop" and len(state.hole) == 2
        if mode == "yes":
            if not isinstance(act, Raise) or pot >= target:
                return act
            if pre:
                if not any(a.get("action") in ("raise", "all_in") for a in state.history
                           if a.get("street") == "preflop"):
                    return self.raise_to(state, max(act.amount, int(self.P(state, "market_open_bb") * bb)))
                return act
            # Postflop bet/raise: size it so a call takes the pot to the target, capped at 1.5x pot.
            need = state.current_bet + (target - pot) / 2
            return self.raise_to(state, max(act.amount, int(min(need, state.current_bet + 1.5 * pot))))
        # mode == "no": stay out of big pots unless holding a premium preflop.
        if pre and self.pf_eq(state.hole) >= self.P(state, "market_no_keep"):
            return act
        if isinstance(act, (Raise, AllIn)):
            if state.can_check:
                return Check()
            return Call() if not pre else Fold()
        if pre and isinstance(act, Call) and state.to_call > bb // 2:
            return Fold()
        return act

    def base_action(self, state):
        try:
            self.reads_on = bool(self.P(state, "use_reads"))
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

        behind_arch = [self.arch(state.players[i].team_id) for i in live
                       if i != state.me and i not in acted]
        if not raises:
            thr = OPEN_EQ.get(min(behind, 5), 0.56) + tight + 0.01 * limpers
            size = 2.5 * bb + limpers * bb
            if limpers:
                size = 4 * bb + limpers * bb  # isolate limpers bigger
            if any(a in ("station", "maniac") for a in behind_arch):
                size += bb
            elif behind_arch and all(a in ("nit", "folder", "crash") for a in behind_arch):
                thr -= 0.05 if all(a == "crash" for a in behind_arch) else 0.035
                size = 2.2 * bb + limpers * bb
            if all(a == "crash" for a in behind_arch) and behind_arch and not limpers:
                thr = 0.0  # crashed bots fold everything: steal any two
            if eq >= thr:
                self.aggressor = True
                return self.raise_to(state, int(size))
            if state.can_check:
                return Check()
            # small blind completing / limping behind
            if state.to_call <= bb // 2 and eq >= 0.50 + tight:
                return Call()
            return Fold()

        last = raises[-1]
        rtid = last.get("team_id")
        adj = self.loose(rtid) * 0.25 if reads else 0.0
        ra = self.arch(rtid)
        if ra == "maniac":
            adj += 0.05
        elif ra in ("nit", "passive"):
            adj -= 0.04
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
        if state.variant == "nlhe" and len(state.hole) == 2:
            eq = range_equity(state.hole, state.board, self.ranges(state, opps), 350 if n <= 2 else 250)
        else:
            eq = equity(state.hole, state.board, n, state.variant, iterations=iters)
        pot = state.pot
        to_call = state.to_call
        stack = state.my_stack
        reads = self.P(state, "use_reads")
        value_eq = self.P(state, "value_eq")
        raise_eq = self.P(state, "raise_eq")

        archs = [self.arch(p.team_id) for p in opps]
        station = any(a == "station" for a in archs)
        maniac = any(a == "maniac" for a in archs)
        folders = bool(archs) and all(a in ("folder", "nit", "crash") for a in archs)
        if station:
            value_eq -= 0.04
        if to_call <= 0:
            if maniac and n == 1 and value_eq <= eq < 0.85 and state.street != "river" \
                    and random.random() < 0.6:
                return Check()  # let the maniac bet into us
            if eq >= value_eq and state.can_raise:
                frac = self.P(state, "value_size")
                if station:
                    frac = max(frac, 0.9)
                if eq >= 0.80:
                    frac = max(frac, 1.0 if state.street == "river" else 0.85)
                self.aggressor = True
                return self.raise_to(state, state.current_bet + int(pot * frac))
            if state.can_raise and self.aggressor and not station and not maniac:
                bf = self.P(state, "bluff_freq")
                if folders:
                    bf = max(bf, 0.65)
                if n == 1 and state.street == "flop" and random.random() < bf:
                    return self.raise_to(state, int(pot * 0.33))
                if n == 1 and folders and state.street == "turn" and random.random() < 0.45:
                    return self.raise_to(state, int(pot * 0.5))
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
            ba = self.arch(bettor)
            if ba == "maniac":
                disc *= 0.5
            elif ba in ("passive", "nit", "station"):
                disc *= 1.4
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


