"""Game variants.

Every variant is described by data, not code paths scattered through the
table logic: how many hole cards, which deck, the betting limit, how a hand
is ranked, and two optional twists (Red River's extra street, Crazy
Pineapple's discard). Adding a variant means adding one entry here.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..cards import full_deck
from ..evaluator import evaluate, evaluate_omaha


@dataclass(frozen=True)
class Variant:
    key: str
    name: str
    hole_cards: int = 2
    pot_limit: bool = False
    short_deck: bool = False
    omaha: bool = False            # must use exactly 2 hole + 3 board
    red_river: bool = False        # red river card -> one more card and betting round
    discard_after_flop: bool = False  # Crazy Pineapple: discard 1 hole card after the flop
    description: str = ""

    def deck(self) -> list[int]:
        return full_deck(self.short_deck)

    def evaluate(self, hole, board) -> int:
        if self.omaha:
            return evaluate_omaha(tuple(hole), tuple(board), self.short_deck)
        return evaluate(list(hole) + list(board), self.short_deck)

    def rules(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "hole_cards": self.hole_cards,
            "betting": "pot_limit" if self.pot_limit else "no_limit",
            "short_deck": self.short_deck,
            "must_use_two_hole_cards": self.omaha,
            "red_river": self.red_river,
            "discard_after_flop": self.discard_after_flop,
            "description": self.description,
        }


NLHE = Variant(
    "nlhe", "No-Limit Hold'em",
    description="Standard Texas Hold'em. Two hole cards, five board cards, no-limit betting.",
)
PLO = Variant(
    "plo", "Pot-Limit Omaha", hole_cards=4, pot_limit=True, omaha=True,
    description="Four hole cards. Your hand must use exactly two hole cards and exactly "
    "three board cards. Raises are capped at the size of the pot.",
)
RED_RIVER = Variant(
    "red_river", "Red River Hold'em", red_river=True,
    description="Hold'em, but if the river card is a heart or a diamond, a sixth board "
    "card is dealt followed by one more betting round. Best five of all your cards plays.",
)
SHORT_DECK = Variant(
    "short_deck", "Short Deck Hold'em", short_deck=True,
    description="Hold'em with a 36-card deck (2 through 5 removed). A flush beats a full "
    "house, and A-6-7-8-9 is the lowest straight.",
)
CRAZY_PINEAPPLE = Variant(
    "crazy_pineapple", "Crazy Pineapple", hole_cards=3, discard_after_flop=True,
    description="Three hole cards. After the flop is dealt (before flop betting) every "
    "player still in the hand discards one hole card, then it plays as Hold'em.",
)

VARIANTS: dict[str, Variant] = {
    v.key: v for v in (NLHE, PLO, RED_RIVER, SHORT_DECK, CRAZY_PINEAPPLE)
}

DEALERS_CHOICE = [NLHE.key, PLO.key, RED_RIVER.key, SHORT_DECK.key, CRAZY_PINEAPPLE.key]
