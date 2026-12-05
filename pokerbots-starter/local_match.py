"""Play bots against each other on your laptop with the real engine.

    python local_match.py my_bot.py bots/house/equity_bot.py bots/house/aggro_bot.py
    python local_match.py my_bot.py bots/house/*.py --hands 500 --variant dealers_choice
    python local_match.py my_bot.py bots/house/random_bot.py --variant plo --show 3

Each bot runs in its own process with the same 1-second decision limit and
the same protocol as the event server, so if it works here it will work
there. (Locally there is no sandbox; on the server there is.)

Requires Python 3.10+. numpy is optional (it is installed on the server).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pokerbots.cards import fmt_many  # noqa: E402
from pokerbots.engine.driver import play_hand  # noqa: E402
from pokerbots.engine.table import Hand, Player  # noqa: E402
from pokerbots.engine.variants import DEALERS_CHOICE, VARIANTS  # noqa: E402
from pokerbots.runner import BotProcess, SandboxConfig  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bots", nargs="+", help="2 to 6 bot files")
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--variant", default="nlhe", help="nlhe, plo, red_river, short_deck, "
                    "crazy_pineapple, or dealers_choice")
    ap.add_argument("--stack", type=int, default=10000)
    ap.add_argument("--time-limit", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--show", type=int, default=0, help="print the action of the first N hands")
    args = ap.parse_args()

    if not 2 <= len(args.bots) <= 6:
        ap.error("give between 2 and 6 bot files")
    if args.variant != "dealers_choice" and args.variant not in VARIANTS:
        ap.error(f"unknown variant {args.variant}")
    rng = random.Random(args.seed)
    cfg = SandboxConfig(backend="local")
    labels = []
    for i, path in enumerate(args.bots):
        name = Path(path).stem
        labels.append(name if name not in labels else f"{name}#{i}")
    procs = [BotProcess(lbl, path, cfg, label=lbl) for lbl, path in zip(labels, args.bots)]
    print(f"starting {len(procs)} bots…")
    ok = await asyncio.gather(*(p.start() for p in procs))
    for p, good in zip(procs, ok):
        if not good:
            print(f"\n{p.label} failed to start:\n{p.log_tail(4000)}")
    if not all(ok):
        await asyncio.gather(*(p.stop() for p in procs))
        return 1
    teams = [{"team_id": lbl, "name": lbl} for lbl in labels]
    variants = DEALERS_CHOICE if args.variant == "dealers_choice" else [args.variant]
    for p, lbl in zip(procs, labels):
        p.notify({"type": "round_start", "info": {
            "phase": "local", "variants": variants, "small_blind": 50, "big_blind": 100,
            "starting_stack": args.stack, "max_rebuys": 10**6,
            "time_limit_ms": int(args.time_limit * 1000), "team_id": lbl, "teams": teams}})

    stacks = {lbl: args.stack for lbl in labels}
    buyins = {lbl: args.stack for lbl in labels}
    order = list(range(len(procs)))
    button = 0
    variant = variants[0]
    for n in range(args.hands):
        if n % len(order) == 0:
            variant = rng.choice(variants)
        players = [Player(labels[i], labels[i], stacks[labels[i]]) for i in order]
        hand = Hand(f"local-{n}", VARIANTS[variant], players, button, 50, 100,
                    random.Random(rng.getrandbits(64)))

        def show(hd, rec, status, ms):
            src = f" ({rec['source']})" if rec.get("source") else ""
            print(f"    [{rec['street']:>7}] {rec['team_id']:<16} {rec['action']:<6} "
                  f"{rec['amount'] or '':>6}  {ms:6.1f} ms{src}")

        if n < args.show:
            print(f"\nhand {n + 1} · {VARIANTS[variant].name}")
            for p in players:
                print(f"  {p.team_id:<16} {' '.join(fmt_many(p.hole))}  stack {p.stack}")
        res = await play_hand(hand, [procs[i] for i in order], time_limit=args.time_limit,
                              on_action=show if n < args.show else None,
                              hand_numbers=[n + 1] * len(order))
        if n < args.show:
            print(f"  board: {' '.join(res['board'])}")
            for p in res["players"]:
                extra = f" shows {' '.join(p['shown'])} ({p['hand_name']})" if p["shown"] else ""
                print(f"  {p['team_id']:<16} {p['delta']:+d}{extra}")
        for p in hand.players:
            stacks[p.team_id] = p.stack
            if p.stack == 0:
                stacks[p.team_id] = args.stack
                buyins[p.team_id] += args.stack
        button = (button + 1) % len(order)

    print(f"\nresults after {args.hands} hands ({args.variant}):")
    print(f"  {'bot':<18}{'P&L':>10}{'bb/100':>9}{'rebuys':>8}{'avg ms':>8}{'max ms':>8}{'timeouts':>9}{'errors':>7}")
    for p, lbl in sorted(zip(procs, labels), key=lambda x: -(stacks[x[1]] - buyins[x[1]])):
        pnl = stacks[lbl] - buyins[lbl]
        c = p.counters.to_dict()
        print(f"  {lbl:<18}{pnl:>+10}{pnl / 100 / max(1, args.hands) * 100:>9.1f}"
              f"{buyins[lbl] // args.stack - 1:>8}{c['mean_ms']:>8}{c['max_ms']:>8}{c['timeouts']:>9}{c['errors']:>7}")
    for p in procs:
        tail = p.log_tail(1500).strip()
        if tail:
            print(f"\n--- last log lines from {p.label} ---\n{tail}")
    await asyncio.gather(*(p.stop() for p in procs))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
