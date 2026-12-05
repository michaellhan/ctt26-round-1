"""Pure-Python poker hand evaluator.

`evaluate(cards)` takes 5..8 card ints and returns an int; a bigger int is a
better hand. It looks at all the cards at once (no 21-combination loop), so a
7-card evaluation is a few microseconds.

Short Deck (36 cards, 6..A) differs in two ways, both handled by `short=True`:
  * a flush beats a full house
  * the lowest straight is A-6-7-8-9 (the ace plays low)

Omaha hands must use exactly two hole cards and three board cards; use
`evaluate_omaha`.
"""

from __future__ import annotations

from itertools import combinations

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)

CATEGORY_NAMES = {
    HIGH_CARD: "High Card",
    PAIR: "Pair",
    TWO_PAIR: "Two Pair",
    TRIPS: "Three of a Kind",
    STRAIGHT: "Straight",
    FLUSH: "Flush",
    FULL_HOUSE: "Full House",
    QUADS: "Four of a Kind",
    STRAIGHT_FLUSH: "Straight Flush",
}

# Category -> strength slot. Short Deck swaps flush and full house.
_SLOT_STD = list(range(9))
_SLOT_SHORT = list(range(9))
_SLOT_SHORT[FLUSH], _SLOT_SHORT[FULL_HOUSE] = FULL_HOUSE, FLUSH
_CAT_FROM_SLOT_SHORT = {v: k for k, v in enumerate(_SLOT_SHORT)}


def _make(slot: int, ranks) -> int:
    v = slot
    n = 0
    for r in ranks:
        v = (v << 4) | r
        n += 1
        if n == 5:
            break
    while n < 5:
        v <<= 4
        n += 1
    return v


def _straight_high(mask: int, min_rank: int) -> int:
    """Highest straight in a rank bitmask (bit r set = rank r present), or 0."""
    for hi in range(14, min_rank + 3, -1):
        window = 0b11111 << (hi - 4)
        if mask & window == window:
            return hi
    wheel = (1 << 14)
    for r in range(min_rank, min_rank + 4):
        wheel |= 1 << r
    if mask & wheel == wheel:
        return min_rank + 3
    return 0


def evaluate(cards, short: bool = False) -> int:
    """Best 5-card value from 5..8 cards (any combination)."""
    slot = _SLOT_SHORT if short else _SLOT_STD
    min_rank = 6 if short else 2
    counts = [0] * 15
    by_suit = ([], [], [], [])
    mask = 0
    for c in cards:
        r = c >> 2
        counts[r] += 1
        by_suit[c & 3].append(r)
        mask |= 1 << r

    best = 0

    for s in range(4):
        if len(by_suit[s]) >= 5:
            fr = sorted(by_suit[s], reverse=True)
            fmask = 0
            for r in fr:
                fmask |= 1 << r
            sh = _straight_high(fmask, min_rank)
            if sh:
                return _make(slot[STRAIGHT_FLUSH], (sh,))
            best = _make(slot[FLUSH], fr)
            break

    quads = []
    trips = []
    pairs = []
    singles = []
    for r in range(14, 1, -1):
        n = counts[r]
        if n == 4:
            quads.append(r)
        elif n == 3:
            trips.append(r)
        elif n == 2:
            pairs.append(r)
        elif n == 1:
            singles.append(r)

    if quads:
        q = quads[0]
        kick = max([r for r in range(2, 15) if counts[r] and r != q], default=0)
        return max(best, _make(slot[QUADS], (q, kick)))

    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = max(trips[1] if len(trips) > 1 else 0, pairs[0] if pairs else 0)
        best = max(best, _make(slot[FULL_HOUSE], (t, p)))
        return best  # nothing below can beat a full house or the flush found above

    if best:  # flush (no full house possible here)
        return best

    sh = _straight_high(mask, min_rank)
    if sh:
        return _make(slot[STRAIGHT], (sh,))

    if trips:
        t = trips[0]
        kick = sorted(pairs + singles, reverse=True)[:2]
        return _make(slot[TRIPS], [t] + kick)

    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kick = max(pairs[2:] + singles, default=0)
        return _make(slot[TWO_PAIR], (p1, p2, kick))

    if pairs:
        return _make(slot[PAIR], [pairs[0]] + singles[:3])

    return _make(slot[HIGH_CARD], singles[:5])


def evaluate_omaha(hole, board, short: bool = False) -> int:
    """Omaha: exactly two hole cards plus exactly three board cards."""
    best = 0
    boards = list(combinations(board, 3))
    for h in combinations(hole, 2):
        for b in boards:
            v = evaluate(h + b, short)
            if v > best:
                best = v
    return best


def category(value: int, short: bool = False) -> int:
    slot = value >> 20
    return _CAT_FROM_SLOT_SHORT[slot] if short else slot


def describe(value: int, short: bool = False) -> str:
    return CATEGORY_NAMES[category(value, short)]
