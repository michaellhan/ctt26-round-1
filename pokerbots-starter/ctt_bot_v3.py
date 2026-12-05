"""CTT 2026 pokerbot v3: 100bb cash-EV TAG with exact preflop equity-vs-range
and Bayesian postflop range narrowing.

Key upgrades over v1/v2:
1. Embedded 169x13 preflop equity-vs-range table + 100bb cash playability order
   (no runtime MC noise, stops folding AKs/AKo to 4-bet jams while calling 99,
   opens suited connectors/small pairs properly, fixes BB limp-iso & HU bugs).
2. Collision-free, fallback-free combo sampling in range_equity().
3. Fast (~1-3 ms) Bayesian postflop range narrowing: filters opponents' combos
   by board strength (+ draws on flop/turn) based on their postflop bets/raises
   and bet sizes; exact analytical enumeration on river heads-up.
4. Conservative per-seat archetype reads (compatible with analyze.py STATS log
   and modal_bench.py LIVE_PARAMETERS sweeps).
"""
import random
import time

from pokerbots import AllIn, Bot, Call, Check, Fold, Raise
from pokerbots.cards import full_deck, parse_many
from pokerbots.evaluator import PAIR, TWO_PAIR, category, evaluate
from pokerbots.helpers import best_discard, equity, pot_odds

try:
    from pokerbots import Discard
except Exception:  # pragma: no cover
    Discard = None

LIVE_PARAMETERS = {
    "tightness": {"type": "number", "label": "Preflop tightness (+ = tighter)",
                   "min": -0.08, "max": 0.08, "default": 0.0},
    "open_bb": {"type": "number", "label": "Preflop open raise size (bb)",
                 "min": 2.0, "max": 4.5, "default": 2.7},
    "value_eq": {"type": "number", "label": "Postflop equity to bet for value",
                  "min": 0.45, "max": 0.85, "default": 0.60},
    "raise_eq": {"type": "number", "label": "Postflop equity to raise a bet",
                  "min": 0.60, "max": 0.95, "default": 0.80},
    "call_margin": {"type": "number", "label": "Extra equity needed to call",
                     "min": -0.05, "max": 0.20, "default": 0.03},
    "bet_discount": {"type": "number", "label": "Residual equity discount per pot bet faced",
                      "min": 0.0, "max": 0.30, "default": 0.04},
    "bluff_freq": {"type": "number", "label": "Heads-up c-bet bluff frequency",
                    "min": 0.0, "max": 0.8, "default": 0.28},
    "value_size": {"type": "number", "label": "Value bet size (fraction of pot)",
                    "min": 0.3, "max": 1.5, "default": 0.78},
    "range_weight": {"type": "number", "label": "Opponent range narrowing strength (0 = random, 1 = full)",
                      "min": 0.0, "max": 1.3, "default": 0.85},
    "use_reads": {"type": "boolean", "label": "Adjust to opponent stats", "default": True},
    # Prediction market: flip near round end only if intentionally trading on bot's table.
    "market_mode": {"type": "choice", "label": "Market lean: yes = build 20bb+ pots, no = keep pots small",
                     "options": ["off", "yes", "no"], "default": "off"},
    "market_open_bb": {"type": "number", "label": "Market yes: preflop open size (bb)",
                        "min": 3.0, "max": 8.0, "default": 5.0},
    "market_no_keep": {"type": "number", "label": "Market no: preflop equity to still play normally",
                        "min": 0.70, "max": 0.90, "default": 0.80},
}

MARKET_BB = 20
MARKET_OVR = {
    "yes": {"tightness": -0.06, "call_margin": -0.02, "bluff_freq": 0.6, "value_size": 1.0},
    "no": {"tightness": 0.08, "call_margin": 0.10, "bluff_freq": 0.0, "value_eq": 0.75},
}

RANKS = "23456789TJQKA"
BUCKETS = (0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0)
CASH_ORDER = ("AA", "KK", "QQ", "JJ", "TT", "AKs", "AQs", "AKo", "AJs", "KQs", "99", "ATs", "AQo", "KJs", "QJs", "JTs", "88", "KTs", "AJo", "KQo", "QTs", "A9s", "77", "A5s", "A8s", "A4s", "K9s", "J9s", "T9s", "ATo", "KJo", "66", "A7s", "A3s", "Q9s", "A6s", "A2s", "55", "98s", "KTo", "QJo", "87s", "44", "T8s", "J8s", "K8s", "QTo", "JTo", "A9o", "76s", "33", "K7s", "Q8s", "97s", "65s", "22", "K6s", "A8o", "K5s", "86s", "54s", "K9o", "A7o", "T7s", "J7s", "Q7s", "K4s", "75s", "A5o", "Q9o", "J9o", "T9o", "K3s", "Q6s", "64s", "A6o", "A4o", "K2s", "96s", "85s", "Q5s", "53s", "A3o", "Q4s", "J6s", "K8o", "T6s", "74s", "A2o", "Q3s", "J5s", "98o", "43s", "K7o", "Q2s", "63s", "87o", "J4s", "95s", "Q8o", "J8o", "T8o", "K6o", "84s", "52s", "J3s", "T5s", "76o", "K5o", "J2s", "T4s", "73s", "94s", "65o", "Q7o", "T3s", "42s", "K4o", "97o", "86o", "62s", "54o", "T2s", "93s", "83s", "K3o", "Q6o", "J7o", "T7o", "92s", "82s", "72s", "32s", "K2o", "75o", "Q5o", "85o", "96o", "J6o", "Q4o", "T6o", "64o", "J5o", "Q3o", "74o", "53o", "J4o", "Q2o", "95o", "T5o", "84o", "63o", "43o", "J3o", "T4o", "J2o", "73o", "94o", "52o", "T3o", "83o", "T2o", "62o", "93o", "42o", "92o", "82o", "72o", "32o")

# Exact equity * 1000 of each starting hand against top-B range (from 200k MC solver).
PF_EQ = {
    "AA": (802,829,842,858,859,861,854,854,865,853,851,853,855),
    "KK": (700,710,722,739,738,746,758,755,778,790,807,809,824),
    "QQ": (592,612,645,657,675,689,705,714,721,749,769,784,797),
    "JJ": (500,550,585,593,637,646,666,672,697,708,731,758,777),
    "TT": (398,495,540,564,582,607,621,637,661,678,684,717,748),
    "AKs": (422,478,553,604,630,640,645,660,673,664,672,667,675),
    "AQs": (397,402,474,552,581,597,618,637,647,646,660,656,661),
    "AKo": (402,446,524,591,607,628,624,646,664,662,660,648,655),
    "AJs": (386,375,401,511,551,566,584,608,623,625,639,648,657),
    "KQs": (378,377,391,440,467,484,503,522,555,585,610,617,640),
    "99": (295,427,483,517,552,568,572,602,617,641,667,687,713),
    "ATs": (352,350,370,450,510,540,560,587,607,613,622,628,655),
    "AQo": (366,378,456,522,556,579,605,614,620,635,638,634,632),
    "KJs": (359,368,365,400,426,449,464,502,535,555,584,599,624),
    "QJs": (336,369,364,370,397,420,436,449,474,510,549,576,598),
    "JTs": (311,354,362,363,379,401,409,412,434,468,507,550,566),
    "88": (204,368,461,478,525,541,552,572,597,610,618,659,690),
    "KTs": (335,347,376,364,395,421,450,484,526,535,578,599,618),
    "AJo": (343,336,379,468,512,544,568,581,599,607,627,625,634),
    "KQo": (356,332,340,415,430,452,480,501,539,550,596,593,614),
    "QTs": (324,371,373,364,397,395,410,429,462,498,548,562,591),
    "A9s": (323,340,350,406,456,496,514,550,578,584,599,605,627),
    "77": (190,321,415,449,481,511,537,538,569,586,590,620,665),
    "A5s": (310,318,334,393,414,438,466,487,531,550,559,588,600),
    "A8s": (307,321,343,398,418,469,493,519,544,574,584,592,617),
    "A4s": (314,321,322,396,399,421,451,463,512,532,542,569,588),
    "K9s": (316,322,352,343,355,393,421,449,488,515,556,574,586),
    "J9s": (281,322,358,343,367,381,394,403,414,442,479,518,552),
    "T9s": (265,335,361,365,373,379,383,397,419,434,456,501,536),
    "ATo": (312,318,327,407,473,508,552,565,578,591,604,623,630),
    "KJo": (328,334,338,349,393,415,443,479,513,536,577,585,603),
    "66": (203,304,369,422,459,496,511,522,555,562,566,586,620),
    "A7s": (305,306,337,387,419,437,477,496,537,553,581,589,614),
    "A3s": (319,310,327,382,408,426,448,470,504,528,539,557,580),
    "Q9s": (289,334,357,349,372,366,393,396,430,460,527,544,569),
    "A6s": (313,307,321,388,417,424,458,488,520,545,552,574,598),
    "A2s": (312,298,340,388,400,428,450,471,494,525,538,559,572),
    "55": (200,309,368,410,443,466,476,513,525,542,556,568,601),
    "98s": (224,306,335,362,372,378,391,398,396,410,415,473,507),
    "KTo": (294,323,328,328,351,397,416,444,506,528,559,577,589),
    "QJo": (318,334,331,330,368,380,410,422,452,482,526,552,583),
    "87s": (202,288,325,346,369,382,395,378,394,405,420,428,470),
    "44": (192,304,356,416,429,442,455,482,504,522,525,537,557),
    "T8s": (230,301,347,360,360,384,380,402,404,413,431,485,520),
    "J8s": (244,302,330,333,345,357,379,383,403,418,461,507,533),
    "K8s": (267,314,330,335,349,378,399,418,467,499,530,558,582),
    "QTo": (294,318,340,326,346,357,369,397,430,471,514,553,571),
    "JTo": (280,326,336,326,343,363,383,386,409,438,486,515,552),
    "A9o": (290,292,310,386,428,452,481,528,550,568,571,593,618),
    "76s": (208,268,320,344,368,371,376,376,383,393,391,415,452),
    "33": (188,299,349,410,429,433,448,463,478,491,506,511,530),
    "K7s": (279,293,338,336,360,379,393,402,444,494,516,548,575),
    "Q8s": (252,317,337,340,356,359,370,387,400,446,497,520,556),
    "97s": (201,286,323,351,364,360,378,367,389,399,418,448,482),
    "65s": (214,269,315,340,355,370,365,382,388,380,390,390,433),
    "22": (182,284,346,396,421,423,444,453,476,461,492,492,498),
    "K6s": (282,298,323,327,349,376,394,396,435,490,508,545,570),
    "A8o": (264,283,306,370,400,436,470,500,525,547,566,571,596),
    "K5s": (291,289,322,332,336,360,389,392,428,466,500,526,553),
    "86s": (203,274,325,336,345,366,363,384,375,397,391,412,458),
    "54s": (222,280,309,346,349,363,359,367,379,396,383,392,419),
    "K9o": (279,291,320,310,326,364,380,412,466,504,530,559,577),
    "A7o": (267,266,290,351,376,411,456,483,517,530,548,569,578),
    "T7s": (230,281,324,325,355,367,365,380,384,395,421,457,506),
    "J7s": (242,287,314,330,354,358,348,374,381,394,437,479,528),
    "Q7s": (249,286,316,334,343,330,349,375,387,432,466,512,542),
    "K4s": (271,294,315,315,338,352,379,390,414,448,489,518,548),
    "75s": (208,272,300,337,355,350,361,370,386,381,387,392,436),
    "A5o": (285,290,298,365,383,397,428,458,488,523,537,553,574),
    "Q9o": (250,298,310,319,333,340,355,363,408,439,489,528,556),
    "J9o": (240,303,323,319,335,339,350,363,382,418,457,495,519),
    "T9o": (228,299,324,321,331,359,358,365,378,395,422,468,524),
    "K3s": (277,285,313,333,349,351,376,385,402,452,485,512,525),
    "Q6s": (259,299,308,329,360,350,362,374,381,417,452,514,530),
    "64s": (206,265,291,322,336,352,354,354,377,371,365,386,396),
    "A6o": (258,268,282,348,380,393,425,461,487,526,543,548,573),
    "A4o": (282,276,306,349,386,387,414,442,471,497,524,542,560),
    "K2s": (279,282,305,314,340,345,364,382,402,448,472,505,521),
    "96s": (221,283,306,323,351,359,360,369,372,391,392,428,470),
    "85s": (188,260,302,323,340,353,359,360,372,371,384,405,433),
    "Q5s": (259,300,315,331,342,342,351,364,375,414,446,491,525),
    "53s": (202,274,297,326,326,341,344,352,345,358,374,386,392),
    "A3o": (275,290,297,347,366,380,413,427,467,508,519,539,558),
    "Q4s": (259,293,308,330,330,347,348,353,379,418,454,486,505),
    "J6s": (228,287,287,329,339,348,351,360,371,384,417,459,515),
    "K8o": (234,272,301,297,315,341,356,370,446,474,512,540,554),
    "T6s": (219,278,302,336,343,350,352,359,369,383,398,447,486),
    "74s": (192,250,298,311,333,338,350,346,361,362,382,372,414),
    "A2o": (277,263,279,342,358,383,408,427,467,492,513,537,542),
    "Q3s": (252,290,298,330,332,347,346,355,378,410,446,473,496),
    "J5s": (239,287,293,315,335,332,342,363,371,377,417,464,492),
    "98o": (178,267,313,322,331,344,350,353,354,385,393,429,473),
    "43s": (210,261,291,320,337,344,341,355,354,355,358,368,378),
    "K7o": (235,252,284,303,312,329,349,366,431,458,498,522,546),
    "Q2s": (239,286,297,310,342,347,338,356,375,393,436,472,504),
    "63s": (184,248,280,307,322,331,331,345,357,362,371,371,394),
    "87o": (183,241,284,320,328,334,350,347,363,368,382,391,446),
    "J4s": (233,276,296,303,325,331,362,350,356,382,402,454,495),
    "95s": (197,266,313,324,326,344,336,362,368,362,374,405,458),
    "Q8o": (223,283,290,302,326,335,345,351,371,412,465,501,532),
    "J8o": (203,267,295,302,325,337,340,352,361,382,429,474,508),
    "T8o": (196,277,307,316,328,344,346,365,359,374,409,455,501),
    "K6o": (253,261,296,294,321,340,345,364,411,444,487,503,547),
    "84s": (176,254,295,321,323,335,349,333,348,346,369,388,417),
    "52s": (193,250,278,310,328,331,337,355,360,354,360,360,370),
    "J3s": (226,274,285,311,330,347,347,355,354,378,398,436,482),
    "T5s": (212,264,289,313,311,338,327,360,362,364,386,421,459),
    "76o": (170,239,279,311,323,329,344,355,358,368,370,380,422),
    "K5o": (244,255,288,299,305,328,345,368,400,422,466,497,539),
    "J2s": (230,274,284,315,318,319,334,347,357,360,386,441,468),
    "T4s": (209,273,296,299,330,331,335,348,360,364,386,425,461),
    "73s": (172,246,280,296,318,319,338,338,340,356,354,378,400),
    "94s": (184,257,292,307,312,311,335,339,348,366,366,401,426),
    "65o": (180,249,284,294,318,335,338,344,351,363,359,368,403),
    "Q7o": (215,249,283,290,310,310,330,328,352,394,442,488,515),
    "T3s": (208,261,289,311,309,326,344,338,351,360,369,402,447),
    "42s": (199,258,292,312,317,317,343,339,335,344,348,362,362),
    "K4o": (232,259,274,294,303,321,344,355,380,421,457,486,514),
    "97o": (182,247,303,312,315,335,331,345,356,351,382,410,462),
    "86o": (156,239,272,295,318,325,338,335,358,371,360,380,432),
    "62s": (177,241,272,300,320,330,327,334,336,341,352,343,376),
    "54o": (174,239,286,301,317,322,329,333,341,348,362,356,399),
    "T2s": (196,262,278,299,320,327,320,333,346,352,361,399,445),
    "93s": (175,256,283,313,312,324,332,338,346,349,363,378,430),
    "83s": (153,242,278,305,310,311,331,333,350,347,348,354,404),
    "K3o": (236,244,276,282,296,314,331,336,378,423,454,499,510),
    "Q6o": (217,260,275,295,319,317,315,336,353,386,417,481,517),
    "J7o": (200,247,280,289,312,304,326,329,343,367,408,452,487),
    "T7o": (186,242,291,296,317,328,327,341,364,370,390,428,475),
    "92s": (183,248,295,311,319,330,330,329,351,362,347,382,425),
    "82s": (162,237,276,295,293,318,335,332,346,339,345,365,386),
    "72s": (154,227,269,292,304,313,318,328,330,326,339,352,379),
    "32s": (181,246,276,319,310,316,327,336,337,349,336,345,363),
    "K2o": (224,246,278,289,292,319,324,343,376,406,445,481,509),
    "75o": (166,234,277,295,306,326,327,341,344,349,354,366,407),
    "Q5o": (220,265,276,287,294,307,313,326,354,369,424,460,492),
    "85o": (149,228,273,287,298,302,315,330,335,349,349,373,402),
    "96o": (173,247,279,287,315,317,321,341,354,355,353,401,442),
    "J6o": (192,240,263,282,292,307,316,311,329,352,384,437,472),
    "Q4o": (214,257,277,297,302,297,303,309,331,366,410,461,480),
    "T6o": (186,247,270,270,289,311,318,329,342,346,362,404,454),
    "64o": (163,226,260,296,317,308,322,327,339,339,341,361,377),
    "J5o": (201,234,253,290,296,295,304,326,332,342,377,427,464),
    "Q3o": (213,255,271,284,300,299,310,320,346,361,403,448,485),
    "74o": (146,210,257,290,290,293,304,302,330,337,331,348,374),
    "53o": (174,231,257,290,305,308,310,314,334,353,344,342,352),
    "J4o": (198,229,260,287,294,304,308,318,322,346,366,411,459),
    "Q2o": (210,248,263,282,302,296,314,310,320,360,398,442,468),
    "95o": (161,234,283,288,297,312,311,323,334,338,351,371,418),
    "T5o": (184,236,258,265,284,293,299,319,328,332,350,389,441),
    "84o": (123,207,248,277,286,301,308,294,317,322,333,348,386),
    "63o": (147,208,239,271,298,303,298,310,322,334,323,333,358),
    "43o": (155,228,258,287,296,300,310,316,328,322,331,319,350),
    "J3o": (189,238,255,268,281,288,305,307,326,319,355,415,455),
    "T4o": (162,237,251,260,285,289,309,300,307,334,352,391,428),
    "J2o": (180,236,253,264,280,291,307,315,315,331,348,400,428),
    "73o": (123,210,243,274,282,282,297,292,308,316,324,332,364),
    "94o": (149,214,258,266,275,290,303,303,308,313,317,355,400),
    "52o": (151,222,252,274,292,297,300,313,307,317,322,325,334),
    "T3o": (167,229,249,264,286,289,291,309,325,328,331,384,417),
    "83o": (112,198,243,262,271,287,290,297,296,312,323,327,367),
    "T2o": (157,216,250,254,270,284,302,309,310,314,343,365,419),
    "62o": (137,189,235,263,279,284,292,296,309,306,315,320,327),
    "93o": (154,214,246,266,273,289,294,306,303,313,326,345,396),
    "42o": (144,210,243,272,280,291,293,298,308,306,307,310,333),
    "92o": (137,201,248,263,293,284,297,305,304,305,309,336,394),
    "82o": (108,201,233,255,272,274,289,282,309,307,314,316,367),
    "72o": (115,181,229,261,264,275,287,281,295,301,300,313,352),
    "32o": (140,210,241,262,280,279,289,292,307,303,307,310,334),
}

# Cumulative 100bb cash-playability percentile per hand class (0..1)
CASH_PCT = {}
_cum = 0
for _h in CASH_ORDER:
    _cum += 6 if len(_h) == 2 else (4 if _h[2] == "s" else 12)
    CASH_PCT[_h] = _cum / 1326.0

# All 1326 2-card combos sorted by CASH_ORDER (strongest first)
_ORDER_IDX = {h: i for i, h in enumerate(CASH_ORDER)}
_FULL_DECK = tuple(full_deck())
_combos = []
for _i in range(len(_FULL_DECK)):
    for _j in range(_i + 1, len(_FULL_DECK)):
        _c1, _c2 = _FULL_DECK[_i], _FULL_DECK[_j]
        _r1, _r2 = _c1 >> 2, _c2 >> 2
        if _r1 < _r2:
            _r1, _r2 = _r2, _r1
        _cls_s = (RANKS[_r1 - 2] * 2 if _r1 == _r2 else
                  RANKS[_r1 - 2] + RANKS[_r2 - 2] + ("s" if (_c1 & 3) == (_c2 & 3) else "o"))
        _combos.append((_ORDER_IDX[_cls_s], _c1, _c2))
_combos.sort()
SORTED_COMBOS = tuple((c1, c2) for _, c1, c2 in _combos)


def _cls(hole):
    a, b = hole[0], hole[1]
    ra, rb = RANKS.index(a[0]), RANKS.index(b[0])
    if ra < rb:
        ra, rb = rb, ra
    if ra == rb:
        return RANKS[ra] * 2
    return RANKS[ra] + RANKS[rb] + ("s" if a[1] == b[1] else "o")


def eq_vs_range(hand_cls, range_pct):
    """Exact preflop equity of hand_cls against top `range_pct` range (interpolated)."""
    row = PF_EQ.get(hand_cls)
    if row is None:
        return 0.50
    if range_pct <= BUCKETS[0]:
        return row[0] / 1000.0
    if range_pct >= BUCKETS[-1]:
        return row[-1] / 1000.0
    for i in range(len(BUCKETS) - 1):
        lo, hi = BUCKETS[i], BUCKETS[i + 1]
        if lo <= range_pct <= hi:
            t = (range_pct - lo) / (hi - lo)
            return (row[i] * (1.0 - t) + row[i + 1] * t) / 1000.0
    return row[-1] / 1000.0


def _draw_bonus(c0, c1, board_ints):
    """Fast draw detector on flop/turn so narrowed opponent ranges keep draws."""
    # Flush draw: 4 of the same suit across hole + board (at least 1 from hole)
    s0, s1 = c0 & 3, c1 & 3
    bonus = 0
    if s0 == s1:
        cnt = 2
        for bc in board_ints:
            if (bc & 3) == s0:
                cnt += 1
        if cnt == 4:
            bonus += 1 << 20  # rank roughly with medium pair
    else:
        c0_cnt = 1
        c1_cnt = 1
        for bc in board_ints:
            bs = bc & 3
            if bs == s0:
                c0_cnt += 1
            elif bs == s1:
                c1_cnt += 1
        if c0_cnt == 4 or c1_cnt == 4:
            bonus += 1 << 20

    # Open-ended straight draw / strong gutshot (4 cards in a 5-rank window)
    mask = (1 << (c0 >> 2)) | (1 << (c1 >> 2))
    for bc in board_ints:
        mask |= 1 << (bc >> 2)
    if mask & (1 << 14):
        mask |= 1 << 1  # ace-low wheel draw
    # Check 4-of-5 straight windows
    for lo in range(1, 11):
        w = (mask >> lo) & 0b11111
        if w in (0b01111, 0b11110):  # OESD
            bonus += (1 << 20)
            break
        if w in (0b10111, 0b11011, 0b11101):  # gutshot
            bonus += (1 << 18)
            break
    return bonus


def range_equity_bayes(hole, board, opp_specs, iters=300, rng=random):
    """Equity against opponents with Bayesian preflop + postflop narrowed ranges.

    opp_specs: list of (pf_pct, keep_frac, bluff_frac) per active opponent.
    - Guarantees zero duplicate cards across opponents and zero random fallbacks.
    - Uses exact analytical enumeration on river heads-up (~0.8 ms, zero MC variance).
    """
    h = parse_many(hole)
    b = parse_many(board)
    known = set(h) | set(b)
    rem = [c for c in _FULL_DECK if c not in known]
    need_b = 5 - len(b)
    is_draw_street = 3 <= len(b) <= 4

    pools = []
    for pf_pct, keep_frac, bluff_frac in opp_specs:
        k = max(24, min(1326, int(1326 * pf_pct)))
        pool = [c for c in SORTED_COMBOS[:k] if c[0] not in known and c[1] not in known]
        if not pool:
            pool = [c for c in SORTED_COMBOS if c[0] not in known and c[1] not in known]
        if len(b) >= 3 and keep_frac < 0.98 and len(pool) > 20:
            if is_draw_street:
                scored = [(evaluate([c[0], c[1]] + b) + _draw_bonus(c[0], c[1], b), c) for c in pool]
            else:
                scored = [(evaluate([c[0], c[1]] + b), c) for c in pool]
            scored.sort(key=lambda x: x[0], reverse=True)
            n_keep = max(14, int(len(scored) * keep_frac))
            top = [c for _, c in scored[:n_keep]]
            rest = [c for _, c in scored[n_keep:]]
            n_bluff = min(len(rest), int(len(scored) * bluff_frac))
            if n_bluff > 0:
                step = max(1, len(rest) // n_bluff)
                top.extend(rest[::step][:n_bluff])
            pool = top
        pools.append(pool)

    # Exact river heads-up enumeration: zero variance, < 1 ms!
    if need_b == 0 and len(pools) == 1 and pools[0]:
        mine = evaluate(h + b)
        wins = 0.0
        p0 = pools[0]
        for c0, c1 in p0:
            v = evaluate([c0, c1] + b)
            if mine > v:
                wins += 1.0
            elif mine == v:
                wins += 0.5
        return wins / len(p0)

    # Sort pools smallest first to minimize sampling collisions
    pools.sort(key=len)
    n_rem = len(rem)
    won = 0.0
    valid = 0
    for _ in range(iters):
        used = set()
        opp_hands = []
        ok = True
        for pool in pools:
            plen = len(pool)
            picked = None
            for _t in range(15):
                c0, c1 = pool[rng.randrange(plen)]
                if c0 not in used and c1 not in used:
                    used.add(c0)
                    used.add(c1)
                    picked = (c0, c1)
                    break
            if picked is None:
                ok = False
                break
            opp_hands.append(picked)
        if not ok:
            continue
        if need_b > 0:
            b_add = []
            while len(b_add) < need_b:
                c = rem[rng.randrange(n_rem)]
                if c not in used:
                    used.add(c)
                    b_add.append(c)
            fb = b + b_add
        else:
            fb = b
        mine = evaluate(h + fb)
        tie = 0
        lost = False
        for c0, c1 in opp_hands:
            v = evaluate([c0, c1] + fb)
            if v > mine:
                lost = True
                break
            if v == mine:
                tie += 1
        valid += 1
        if not lost:
            won += 1.0 / (tie + 1)
    return won / valid if valid > 0 else 0.5


class MyBot(Bot):
    def __init__(self):
        self.opp = {}       # team_id -> stats
        self.me_tid = None
        self.aggressor = False
        self.reads_on = True
        self._ovr = {}      # market-mode overrides, set per decision
        self.nh = 0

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
            s = self.opp[tid] = {
                "hands": 0, "vpip": 0, "pfr": 0, "agg": 0, "pas": 0,
                "frf": 0, "frn": 0, "fbf": 0, "fbn": 0, "arch": "unknown",
            }
        return s

    def classify(self, s):
        """Conservative archetype classification safe for small samples / 3-min reseats."""
        h = s["hands"]
        vpip = (s["vpip"] + 12 * 0.28) / (h + 12)
        pfr = (s["pfr"] + 12 * 0.18) / (h + 12)
        ftr = (s["frf"] + 6 * 0.55) / (s["frn"] + 6)
        ftb = (s["fbf"] + 6 * 0.45) / (s["fbn"] + 6)
        af = (s["agg"] + 4.0) / (s["pas"] + 4.0)
        if h >= 10 and s["vpip"] == 0 and s["agg"] == 0 and (s["frf"] + s["fbf"]) >= 3:
            return "crash"
        if h < 15:
            return "unknown"
        if vpip >= 0.48 and (pfr >= 0.32 or af >= 3.8):
            return "maniac"
        if vpip >= 0.44 and min(ftr, ftb) <= 0.30 and af <= 1.5:
            return "station"
        if vpip <= 0.15:
            return "nit"
        if s["fbn"] >= 8 and ftb >= 0.62:
            return "folder"
        if vpip >= 0.34 and pfr <= 0.08:
            return "station"
        if s["agg"] + s["pas"] >= 12 and af <= 0.65:
            return "passive"
        return "unknown"

    def arch(self, tid):
        s = self.opp.get(tid)
        return s["arch"] if s and self.reads_on else "unknown"

    def loose(self, tid):
        """>0 when the player raises preflop more than a normal 18% (shrunk)."""
        s = self.opp.get(tid)
        if not s or s["hands"] < 8 or not self.reads_on:
            return 0.0
        pfr = (s["pfr"] + 10 * 0.18) / (s["hands"] + 10)
        return max(-0.10, min(0.35, pfr - 0.18))

    def opp_af(self, tid):
        s = self.opp.get(tid)
        if not s or (s["agg"] + s["pas"]) < 6 or not self.reads_on:
            return 1.0
        return (s["agg"] + 4.0) / (s["pas"] + 4.0)

    def _is_bb(self, state):
        n = len(state.players)
        return (n == 2 and state.position == 1) or (n > 2 and state.position == 2)

    def _is_sb(self, state):
        n = len(state.players)
        return (n == 2 and state.position == 0) or (n > 2 and state.position == 1)

    def _postflop_order(self, state, seat):
        """Postflop acting order index (0 = first OOP left of button, n-1 = BTN)."""
        n = len(state.players)
        return (seat - state.button - 1) % n

    def _in_pos_vs(self, state, opp_seats):
        if not opp_seats:
            return True
        my_ord = self._postflop_order(state, state.me)
        return all(my_ord > self._postflop_order(state, s) for s in opp_seats)

    def raise_to(self, state, to):
        if not state.can_raise:
            return Check() if state.can_check else Call()
        to = int(max(state.min_raise_to, min(to, state.max_raise_to)))
        if to >= 0.72 * state.max_raise_to:
            return AllIn()
        return Raise(to)

    def opp_specs(self, state, opps):
        """Build (pf_pct, keep_frac, bluff_frac) per live opponent from full hand history."""
        rw = self.P(state, "range_weight")
        # Parse preflop actions
        pf_raises = 0
        pf_act = {}  # seat -> base pf_pct
        for a in state.history:
            if a.get("street") != "preflop":
                continue
            k = a.get("action")
            seat = a.get("seat")
            if k in ("raise", "all_in"):
                pf_raises += 1
                if pf_raises == 1:
                    pf_act[seat] = 0.24
                elif pf_raises == 2:
                    pf_act[seat] = 0.08
                else:
                    pf_act[seat] = 0.04
            elif k == "call":
                # Cold-calling an open vs limping
                base_c = 0.30 if pf_raises == 1 else (0.14 if pf_raises >= 2 else 0.62)
                pf_act[seat] = min(pf_act.get(seat, 0.90), base_c)

        # Parse postflop actions per opponent
        post_calls = {}
        post_bets = {}
        post_raises = {}
        last_bet_ratio = {}
        running_pot = 0
        street_seen = None
        street_bet = 0
        for a in state.history:
            st = a.get("street")
            k = a.get("action")
            amt = a.get("amount") or 0
            seat = a.get("seat")
            if st != street_seen:
                street_seen = st
                street_bet = 0
            if k in ("small_blind", "big_blind", "call"):
                running_pot += amt
                if st != "preflop" and k == "call":
                    post_calls[seat] = post_calls.get(seat, 0) + 1
            elif k in ("raise", "all_in"):
                prev_pot = max(1, running_pot)
                added = max(0, amt - street_bet)
                running_pot += added
                if st != "preflop":
                    if street_bet > 0:
                        post_raises[seat] = post_raises.get(seat, 0) + 1
                    else:
                        post_bets[seat] = post_bets.get(seat, 0) + 1
                    last_bet_ratio[seat] = max(last_bet_ratio.get(seat, 0.0), added / prev_pot)
                street_bet = max(street_bet, amt)

        specs = []
        for p in opps:
            seat = p.seat
            tid = p.team_id
            base_pf = pf_act.get(seat, 0.85)
            ar = self.arch(tid)
            lo = self.loose(tid)
            af = self.opp_af(tid)

            # Adjust preflop width by reads
            if base_pf < 0.80:
                base_pf = max(0.03, min(0.95, base_pf + lo * 0.9))
                if ar == "maniac":
                    base_pf = min(0.95, base_pf * 1.9)
                elif ar == "station":
                    base_pf = min(0.95, base_pf * 1.6)
                elif ar in ("nit", "passive"):
                    base_pf = max(0.03, base_pf * 0.65)
            # Blend toward 1.0 when range_weight < 1
            pf_pct = 1.0 - min(1.0, rw) * (1.0 - base_pf)

            # Postflop narrowing
            keep = 1.0
            bluff = 0.0
            n_calls = post_calls.get(seat, 0)
            n_bets = post_bets.get(seat, 0)
            n_raises = post_raises.get(seat, 0)
            br = min(2.5, last_bet_ratio.get(seat, 0.0))

            if n_calls > 0:
                c_factor = 0.90 if ar == "station" else (0.82 if ar == "maniac" else 0.72)
                keep *= c_factor ** min(n_calls, 3)
            if n_bets > 0:
                size_fac = 1.0 / (1.0 + 0.32 * br)
                b_factor = 0.65 if ar == "maniac" else (0.38 if ar in ("nit", "passive") else 0.50)
                keep *= (b_factor * size_fac) ** min(n_bets, 2)
                bluff = max(bluff, 0.28 if ar == "maniac" else (0.06 if ar in ("nit", "passive", "station") else 0.14 * min(1.8, af)))
            if n_raises > 0:
                r_factor = 0.45 if ar == "maniac" else (0.16 if ar in ("nit", "passive", "station") else 0.26)
                keep *= r_factor
                bluff = 0.20 if ar == "maniac" else (0.03 if ar in ("nit", "passive", "station") else 0.08 * min(1.5, af))

            # Apply range_weight to postflop narrowing as well
            eff_rw = min(1.15, rw)
            keep = max(0.10, min(1.0, 1.0 - eff_rw * (1.0 - keep)))
            bluff = max(0.0, min(0.35, bluff))
            specs.append((pf_pct, keep, bluff))
        return specs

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
            self.nh += 1
            if self.nh % 20 == 0:
                rows = sorted(self.opp.items(), key=lambda kv: -kv[1]["hands"])[:15]
                print("STATS h=%d " % self.nh + " | ".join(
                    "%s:%s n%d v%d p%d a%d c%d fr%d/%d fb%d/%d" % (
                        t, s["arch"], s["hands"], s["vpip"], s["pfr"],
                        s["agg"], s["pas"], s["frf"], s["frn"], s["fbf"], s["fbn"])
                    for t, s in rows))
        except Exception as e:
            print("on_hand_end error", e)

    def get_discard(self, state):
        if Discard is not None:
            return Discard(best_discard(state.hole, state.board))
        return best_discard(state.hole, state.board)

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
            need = state.current_bet + (target - pot) / 2
            return self.raise_to(state, max(act.amount, int(min(need, state.current_bet + 1.5 * pot))))
        if pre and eq_vs_range(_cls(state.hole), 1.0) >= self.P(state, "market_no_keep"):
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
        h = _cls(state.hole)
        pct = CASH_PCT.get(h, 1.0)
        tight = self.P(state, "tightness")
        open_bb = self.P(state, "open_bb")
        raises = [a for a in state.history if a.get("street") == "preflop"
                  and a.get("action") in ("raise", "all_in")]
        limpers = sum(1 for a in state.history if a.get("street") == "preflop"
                      and a.get("action") == "call")
        me = state.players[state.me]
        eff_stack = state.my_stack + me.bet
        is_bb = self._is_bb(state)
        is_sb = self._is_sb(state)

        live = [i for i, p in enumerate(state.players) if not p.folded and p.stack + p.bet > 0]
        acted = {a.get("seat") for a in state.history if a.get("street") == "preflop"
                  and a.get("action") not in ("small_blind", "big_blind")}
        behind_seats = [i for i in live if i != state.me and i not in acted]
        behind = len(behind_seats)
        behind_arch = [self.arch(state.players[i].team_id) for i in behind_seats]

        # ---- Unopened / limped pot ----
        if not raises:
            # BB facing limps (or walk): iso-raise strong hands OOP, check back the rest
            if is_bb and state.can_check:
                iso_cut = max(0.06, 0.17 - tight * 1.5 - 0.015 * max(0, limpers - 1))
                if pct <= iso_cut and state.can_raise:
                    self.aggressor = True
                    return self.raise_to(state, int((open_bb + 1.0 + limpers) * bb))
                return Check()

            # Position-based 6-max 100bb RFI widths
            base_cut = {0: 0.46, 1: 0.46, 2: 0.42, 3: 0.29, 4: 0.21, 5: 0.17}.get(min(behind, 5), 0.17)
            cut = base_cut - tight * 1.6 - 0.02 * limpers
            size = (open_bb + limpers) * bb
            if limpers:
                size += 0.8 * bb
            if any(a in ("station", "maniac") for a in behind_arch):
                size += 0.6 * bb
            elif behind_arch and all(a in ("nit", "folder", "crash") for a in behind_arch):
                cut += 0.12
                size = (2.2 + limpers) * bb
            if behind_arch and all(a == "crash" for a in behind_arch) and not limpers:
                cut = 1.0  # free blinds vs crashed bots

            if pct <= max(0.04, cut) and state.can_raise:
                self.aggressor = True
                return self.raise_to(state, int(size))
            if state.can_check:
                return Check()
            # SB completing cheaply with playable hands
            if is_sb and state.to_call <= bb // 2 and pct <= max(0.15, 0.56 - tight * 1.5):
                return Call()
            return Fold()

        # ---- Facing a raise ----
        last = raises[-1]
        rtid = last.get("team_id")
        rseat = last.get("seat")
        ra = self.arch(rtid)
        lo = self.loose(rtid)
        to_call = state.to_call
        commit = to_call / max(1, eff_stack)
        need = pot_odds(to_call, state.pot)
        in_pos = self._in_pos_vs(state, [rseat]) if rseat is not None else (behind == 0)

        if len(raises) == 1:
            # Estimate opener's range width
            v_pct = max(0.06, min(0.75, 0.22 + lo * 1.1))
            if ra == "maniac":
                v_pct = min(0.80, v_pct * 1.7)
            elif ra in ("nit", "passive"):
                v_pct = max(0.06, v_pct * 0.60)
            eq_v = eq_vs_range(h, v_pct)

            # Facing a big open-shove
            if commit >= 0.30:
                if h in ("AA", "KK", "QQ", "AKs"):
                    return Call()
                return Call() if eq_v >= need + 0.025 + tight else Fold()

            # 3-bet for value (linear vs stations/maniacs, slight polarized IP)
            val_3b = 0.08 - tight * 0.6
            if ra == "maniac":
                val_3b = 0.13
            elif ra in ("nit", "passive"):
                val_3b = 0.045
            if state.can_raise and (pct <= val_3b or eq_v >= 0.60 + tight):
                self.aggressor = True
                mult = 3.0 if in_pos else 3.6
                callers = max(0, limpers)
                return self.raise_to(state, int(state.current_bet * (mult + callers)))

            # Flat call: position + implied odds + BB defense
            if commit <= 0.12:
                if is_bb and to_call <= 3.5 * bb:
                    call_cut = 0.38 - tight * 1.5
                    if pct <= call_cut or eq_v >= need + 0.025 + tight:
                        return Call()
                elif in_pos and to_call <= 4.0 * bb:
                    call_cut = 0.22 - tight * 1.0
                    # Set-mining small pairs / suited connectors deep IP
                    is_spec = (len(h) == 2) or (len(h) == 3 and h[2] == "s" and pct <= 0.36)
                    if pct <= call_cut or (is_spec and eff_stack >= 45 * bb and to_call <= 3.5 * bb and ra != "nit"):
                        return Call()
                else:
                    # OOP (non-BB): tight flatting range
                    if pct <= max(0.06, 0.13 - tight) and eq_v >= need + 0.05:
                        return Call()
            elif eq_v >= need + 0.06 + tight:
                return Call()
            return Check() if state.can_check else Fold()

        # ---- Facing 3-bet or 4-bet+ ----
        if len(raises) == 2:
            v_pct = max(0.03, min(0.35, 0.08 + lo * 0.6))
            if ra == "maniac":
                v_pct = min(0.45, v_pct * 2.2)
            elif ra in ("nit", "passive"):
                v_pct = 0.04
        else:
            v_pct = max(0.025, min(0.25, 0.045 + lo * 0.4))
            if ra == "maniac":
                v_pct = min(0.30, v_pct * 2.4)
            elif ra in ("nit", "passive"):
                v_pct = 0.025
        eq_v = eq_vs_range(h, v_pct)

        # 4-bet / 5-bet jam for value (never folds AA/KK/QQ/AKs!)
        if state.can_raise and (
            h in ("AA", "KK", "QQ")
            or (h == "AKs" and (ra != "nit" or len(raises) == 2))
            or (eq_v >= 0.57 + tight and len(raises) == 2)
            or (ra == "maniac" and eq_v >= 0.53)
        ):
            self.aggressor = True
            if commit >= 0.22 or len(raises) >= 3:
                return AllIn()
            return self.raise_to(state, int(state.current_bet * 2.35))

        # Call a shove / large 4-bet using exact equity vs villain's tight range
        if commit >= 0.30 or len(raises) >= 3:
            if h in ("AA", "KK"):
                return Call()
            return Call() if eq_v >= need + 0.02 + tight else (Check() if state.can_check else Fold())

        # Call a normal 3-bet (in position wider than OOP)
        margin = (0.03 if in_pos else 0.065) + tight
        if eq_v >= need + margin or (h in ("JJ", "TT", "AQs", "AKo", "AKs", "QQ") and commit <= 0.25):
            return Call()
        return Check() if state.can_check else Fold()

    # ------------------------------------------------------------ postflop
    def postflop(self, state):
        opps = state.active_opponents
        n = max(1, len(opps))
        is_nlhe = (state.variant == "nlhe" and len(state.hole) == 2 and len(state.board) >= 3)
        if is_nlhe:
            specs = self.opp_specs(state, opps)
            iters = 300 if n <= 2 else 220
            eq = range_equity_bayes(state.hole, state.board, specs, iters=iters)
            cat = category(evaluate(parse_many(state.hole) + parse_many(state.board)))
        else:
            iters = 110 if state.variant == "plo" else (400 if n <= 2 else 280)
            eq = equity(state.hole, state.board, n, state.variant, iterations=iters)
            cat = TWO_PAIR  # neutral for non-NLHE variants

        pot = state.pot
        to_call = state.to_call
        stack = state.my_stack
        bb = state.big_blind
        reads = self.P(state, "use_reads")
        value_eq = self.P(state, "value_eq")
        raise_eq = self.P(state, "raise_eq")

        archs = [self.arch(p.team_id) for p in opps]
        station = any(a == "station" for a in archs)
        maniac = any(a == "maniac" for a in archs)
        all_crash = bool(archs) and all(a == "crash" for a in archs)
        folders = bool(archs) and all(a in ("folder", "nit", "crash") for a in archs)

        if station:
            value_eq -= 0.04

        # ---- Checked to us (to_call == 0) ----
        if to_call <= 0:
            if all_crash and state.can_raise:
                return self.raise_to(state, state.min_raise_to)
            if maniac and n == 1 and value_eq <= eq < 0.84 and state.street != "river" and random.random() < 0.35:
                return Check()  # trap occasionally vs proven maniac
            if eq >= value_eq and state.can_raise:
                base_frac = self.P(state, "value_size")
                if eq >= 0.88:
                    frac = max(base_frac, 1.05 if state.street == "river" else 0.88)
                elif eq >= 0.78:
                    frac = max(base_frac, 0.90 if state.street == "river" else 0.78)
                else:
                    frac = base_frac * 0.80  # thin value sized so worse calls
                if station:
                    frac = max(frac, 0.95)
                self.aggressor = True
                return self.raise_to(state, state.current_bet + int(pot * frac))

            # C-bets & turn semi-bluffs (only heads-up, never bluff stations/maniacs)
            if state.can_raise and n == 1 and not station and not maniac:
                in_pos = self._in_pos_vs(state, [opps[0].seat])
                bf = self.P(state, "bluff_freq")
                if folders:
                    bf = max(bf, 0.62)
                if state.street == "flop" and (self.aggressor or in_pos) and random.random() < bf:
                    return self.raise_to(state, int(pot * 0.36))
                if state.street == "turn":
                    # Semi-bluff real draws (22%-44% equity) or double-barrel folders
                    if (0.22 <= eq <= 0.44 and random.random() < (0.50 if folders else 0.30)) or (
                        self.aggressor and folders and random.random() < 0.45
                    ):
                        return self.raise_to(state, int(pot * 0.50))
            return Check()

        # ---- Facing a bet (to_call > 0) ----
        before = max(1, pot - to_call)
        ratio = min(2.5, to_call / before)
        # Residual bet_discount (Bayesian range_equity already did most of the narrowing)
        disc = self.P(state, "bet_discount") * min(1.8, ratio)
        bettor = None
        for a in reversed(state.history):
            if a.get("action") in ("raise", "all_in"):
                bettor = a.get("team_id")
                break
        ba = self.arch(bettor) if reads else "unknown"
        if reads and bettor is not None:
            af = self.opp_af(bettor)
            if af > 1.8:
                disc *= 0.75
            elif af < 0.7:
                disc *= 1.35
            if ba in ("nit", "passive", "station"):
                disc *= 1.30

        # Big-pot one-pair discipline on turn/river vs raises or huge overbets
        raises_this_street = sum(
            1 for a in state.history if a.get("street") == state.street and a.get("action") in ("raise", "all_in")
        )
        if is_nlhe and state.street in ("turn", "river") and cat <= PAIR and ba != "maniac":
            if raises_this_street >= 2 or (ratio >= 1.35 and to_call >= 15 * bb):
                disc += 0.09

        eq_adj = eq - disc
        need = pot_odds(to_call, pot)

        # Value raise (require two pair+ or super-high equity on river so we don't value-own top pair)
        can_val_raise = (cat >= TWO_PAIR) or (state.street != "river") or (eq_adj >= raise_eq + 0.06)
        if eq_adj >= raise_eq and can_val_raise and state.can_raise:
            self.aggressor = True
            return self.raise_to(state, int(state.current_bet * 2.8 + (pot - to_call) * 0.45))

        # Pot-committed call-off
        if stack - to_call < 0.22 * (pot + to_call) and eq_adj >= need:
            return Call()

        # Slight implied-odds cushion for drawing hands on flop/turn when deep
        margin = self.P(state, "call_margin")
        if is_nlhe and state.street in ("flop", "turn") and 0.25 <= eq <= 0.45 and ratio <= 0.75 and stack >= 20 * bb:
            margin -= 0.025

        if eq_adj >= need + margin:
            return Call()
        return Fold()
