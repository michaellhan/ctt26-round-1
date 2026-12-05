"""Multi-seed benchmark on top of local_match.py.

    python3 bench.py ctt_bot.py bots/house/equity_bot.py my_bot.py ... --seeds 20 --hands 400

Runs one match per seed and rotates seat order each seed, then reports mean
bb/100 per bot (duplicates merged by file) with a 95% confidence interval.
Compare two candidates: --vs other_bot.py runs the same seeds with the first
bot swapped out and prints the paired difference.
"""
import argparse
import re
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROW = re.compile(r"^\s+(\S+)\s+([+-]?\d+)\s+([+-]?[\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$")


def run(bots, seed, hands, variant="nlhe"):
    k = seed % len(bots)
    order = bots[k:] + bots[:k]
    out = subprocess.run([sys.executable, str(HERE / "local_match.py"), *order,
                          "--hands", str(hands), "--seed", str(seed), "--variant", variant],
                         capture_output=True, text=True, cwd=HERE, timeout=900).stdout
    res = {}
    for line in out.splitlines():
        m = ROW.match(line)
        if m:
            name = m.group(1).split("#")[0]
            r = res.setdefault(name, {"bb": [], "to": 0, "err": 0})
            r["bb"].append(float(m.group(3)))
            r["to"] += int(m.group(7))
            r["err"] += int(m.group(8))
    if not res:
        print(f"seed {seed}: no results\n{out[-800:]}", file=sys.stderr)
    return {n: (st.mean(r["bb"]), r["to"], r["err"]) for n, r in res.items()}


def ci(xs):
    m = st.mean(xs)
    h = 1.96 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")
    return m, h


def bench(bots, seeds, hands, workers, variant="nlhe"):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda s: run(bots, s, hands, variant), range(1, seeds + 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--variant", default="nlhe", help="nlhe, plo, red_river, short_deck, crazy_pineapple, dealers_choice")
    ap.add_argument("--vs", help="alternative to the first bot, for a paired comparison")
    a = ap.parse_args()

    runs = bench(a.bots, a.seeds, a.hands, a.workers, a.variant)
    names = sorted({n for r in runs for n in r})
    print(f"{len(runs)} seeds x {a.hands} hands, variant {a.variant}")
    print(f"{'bot':20s} {'bb/100':>9s} {'±95%':>8s} {'timeouts':>9s} {'errors':>7s}")
    for n in sorted(names, key=lambda n: -st.mean(r[n][0] for r in runs if n in r)):
        xs = [r[n][0] for r in runs if n in r]
        m, h = ci(xs)
        to = sum(r[n][1] for r in runs if n in r)
        er = sum(r[n][2] for r in runs if n in r)
        print(f"{n:20s} {m:9.1f} {h:8.1f} {to:9d} {er:7d}")

    if a.vs:
        base = Path(a.bots[0]).stem
        alt = Path(a.vs).stem
        runs2 = bench([a.vs] + a.bots[1:], a.seeds, a.hands, a.workers, a.variant)
        d = [r2[alt][0] - r1[base][0] for r1, r2 in zip(runs, runs2) if base in r1 and alt in r2]
        if d:
            m, h = ci(d)
            print(f"\npaired: {alt} - {base} = {m:+.1f} ± {h:.1f} bb/100 over {len(d)} seeds")


if __name__ == "__main__":
    main()
