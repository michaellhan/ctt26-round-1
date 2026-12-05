"""Utilities bots may use. All variant-aware.

    from pokerbots.helpers import equity, hand_value, hand_name, pot_odds

`equity` is Monte Carlo, so cost scales with `iterations`. As a guide, on
the event hardware 1,000 heads-up Hold'em iterations take roughly 10-30 ms
and Omaha costs about 10x more. Budget against the 1-second limit.
"""

from __future__ import annotations

import random
from itertools import combinations

from .cards import full_deck, parse_many
from .engine.variants import VARIANTS, Variant
from .evaluator import describe


def _variant(v) -> Variant:
    if isinstance(v, Variant):
        return v
    return VARIANTS[v or "nlhe"]


def hand_value(hole, board, variant="nlhe") -> int:
    """Strength of your made hand (bigger is better). Needs 5+ cards total."""
    var = _variant(variant)
    return var.evaluate(parse_many(hole), parse_many(board))


def hand_name(hole, board, variant="nlhe") -> str:
    var = _variant(variant)
    return describe(hand_value(hole, board, var), var.short_deck)


def pot_odds(to_call: int, pot: int) -> float:
    """Fraction of the final pot you must put in to call. Call if equity > this."""
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def equity(hole, board=(), n_opponents: int = 1, variant="nlhe",
           iterations: int = 500, dead=(), rng: random.Random | None = None) -> float:
    """Chance your hand wins (ties count fractionally) against `n_opponents`
    random hands, completing the board at random.

    For Crazy Pineapple before the discard, opponents are dealt three cards
    and everyone keeps their best two for the flop (an approximation).
    """
    var = _variant(variant)
    rng = rng or random
    hole = parse_many(hole)
    board = parse_many(board)
    dead = parse_many(dead)
    known = set(hole) | set(board) | set(dead)
    deck = [c for c in full_deck(var.short_deck) if c not in known]
    opp_cards = var.hole_cards if not (var.discard_after_flop and len(board) >= 3) else 2
    board_needed = 5 - len(board)
    if board_needed < 0:
        board_needed = 0
    need = board_needed + n_opponents * opp_cards
    if need > len(deck):
        raise ValueError("not enough cards left in the deck")

    def value(h, b):
        if var.discard_after_flop and len(h) == 3:
            return max(var.evaluate(list(pair), b) for pair in combinations(h, 2))
        return var.evaluate(h, b)

    won = 0.0
    for _ in range(iterations):
        draw = rng.sample(deck, need)
        full_board = board + draw[:board_needed]
        if var.red_river and len(full_board) == 5 and full_board[4] & 3 in (1, 2):
            # Red river: one more card. Take it from the unused part of the deck.
            extra = rng.choice([c for c in deck if c not in draw])
            full_board = full_board + [extra]
        mine = value(hole, full_board)
        best_opp = 0
        tie = 0
        pos = board_needed
        beaten = False
        for _o in range(n_opponents):
            oh = draw[pos:pos + opp_cards]
            pos += opp_cards
            ov = value(oh, full_board)
            if ov > mine:
                beaten = True
                break
            if ov == mine:
                tie += 1
            best_opp = max(best_opp, ov)
        if beaten:
            continue
        won += 1.0 / (tie + 1)
    return won / iterations


def best_discard(hole, board) -> str:
    """Crazy Pineapple: the hole card whose removal leaves the best made hand."""
    hole_i = parse_many(hole)
    board_i = parse_many(board)
    nlhe = VARIANTS["nlhe"]
    best_card, best_val = hole[-1], -1
    for i, card in enumerate(hole):
        keep = hole_i[:i] + hole_i[i + 1:]
        v = nlhe.evaluate(keep, board_i) if len(keep) + len(board_i) >= 5 else max(keep)
        if v > best_val:
            best_val, best_card = v, card
    return best_card


def preflop_strength(hole, n_opponents: int = 1, variant="nlhe", iterations: int = 300) -> float:
    """Convenience wrapper: equity with an empty board."""
    return equity(hole, (), n_opponents, variant, iterations)
