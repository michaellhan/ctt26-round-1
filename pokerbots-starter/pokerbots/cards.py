"""Card encoding shared by the engine, the SDK and the bot harness.

Over the wire (and in everything a bot sees) a card is a two-character
string: rank then suit, e.g. "As", "Td", "9h", "2c".

Internally the engine uses small ints for speed: card = rank * 4 + suit,
with rank 2..14 (14 = ace) and suit 0..3 (c, d, h, s).
"""

from __future__ import annotations

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
RED_SUITS = frozenset((1, 2))  # diamonds, hearts


def parse(card: str) -> int:
    if not isinstance(card, str) or len(card) != 2:
        raise ValueError(f"bad card {card!r}")
    r = RANK_CHARS.find(card[0].upper())
    s = SUIT_CHARS.find(card[1].lower())
    if r < 0 or s < 0:
        raise ValueError(f"bad card {card!r}")
    return (r + 2) * 4 + s


def fmt(card: int) -> str:
    return RANK_CHARS[(card >> 2) - 2] + SUIT_CHARS[card & 3]


def rank(card: int) -> int:
    return card >> 2


def suit(card: int) -> int:
    return card & 3


def is_red(card: int) -> bool:
    return (card & 3) in RED_SUITS


def full_deck(short: bool = False) -> list[int]:
    lo = 6 if short else 2
    return [r * 4 + s for r in range(lo, 15) for s in range(4)]


def parse_many(cards) -> list[int]:
    return [c if isinstance(c, int) else parse(c) for c in cards]


def fmt_many(cards) -> list[str]:
    return [fmt(c) for c in cards]
