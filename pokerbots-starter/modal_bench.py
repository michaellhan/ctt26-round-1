"""bench.py on Modal: every (config, seed) match runs in its own container, all at once.

    ../.venv/bin/python modal_bench.py ctt_bot.py bots/house/*.py --seeds 100 --hands 400
    ../.venv/bin/python modal_bench.py ctt_bot_v2.py bots/house/*.py --vs ctt_bot.py
    ../.venv/bin/python modal_bench.py ctt_bot.py bots/house/*.py --sweep value_eq=0.55,0.65,0.7 --sweep bluff_freq=0,0.4
    ../.venv/bin/python modal_bench.py ctt_bot.py bots/house/*.py --set tightness=0.03 --variant dealers_choice

The first bot is the one under test. --vs swaps it for another file; --sweep and --set
override its LIVE_PARAMETERS defaults (by appending assignments to its source, so the bot
must read LIVE_PARAMETERS[k]["default"] at decision time, as ctt_bot.py does). Every
alternative runs on the same seeds and seatings as the baseline and is reported as a paired
bb/100 difference with a 95% CI. Bot files are shipped as source, so each bot must be a
single file (importing only the stdlib and pokerbots).
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if modal.is_local():
    from bench import ROW, ci  # noqa: E402

app = modal.App("ctt-bench")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("numpy")
    .add_local_dir(HERE, "/root/app", ignore=["**/__pycache__", "**/*.pyc", "**/.venv", "**/logs"])
)


@app.function(image=image, cpu=2, memory=1024, timeout=1800, retries=1, max_containers=300)
def run_match(bots: list[tuple[str, str]], seed: int, hands: int, variant: str, time_limit: float) -> str:
    import subprocess

    d = Path("/root/app/_bots")
    d.mkdir(exist_ok=True)
    paths = []
    for name, src in bots:
        p = d / f"{name}.py"
        p.write_text(src)
        paths.append(str(p))
    k = seed % len(paths)
    order = paths[k:] + paths[:k]
    r = subprocess.run([sys.executable, "/root/app/local_match.py", *order, "--hands", str(hands),
                        "--seed", str(seed), "--variant", variant, "--time-limit", str(time_limit)],
                       capture_output=True, text=True, cwd="/root/app", timeout=1700)
    return r.stdout + (f"\n[rc={r.returncode}]\n{r.stderr[-2000:]}" if r.returncode else "")


def parse(out: str) -> dict:
    res = {}
    for line in out.splitlines():
        m = ROW.match(line)
        if m:
            r = res.setdefault(m.group(1).split("#")[0], {"bb": [], "to": 0, "err": 0})
            r["bb"].append(float(m.group(3)))
            r["to"] += int(m.group(7))
            r["err"] += int(m.group(8))
    return {n: (st.mean(r["bb"]), r["to"], r["err"]) for n, r in res.items()}


def value(s: str):
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    try:
        return int(s)
    except ValueError:
        return float(s)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s.replace(".", "p").replace("-", "m"))


def source(path: str, overrides: dict) -> str:
    src = Path(path).read_text()
    if overrides:
        src += "\n\n# modal_bench overrides\n" + "".join(
            f"LIVE_PARAMETERS[{k!r}]['default'] = {v!r}\n" for k, v in overrides.items())
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+", help="2 to 6 bot files; the first is under test")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--variant", default="nlhe")
    ap.add_argument("--time-limit", type=float, default=1.0)
    ap.add_argument("--vs", action="append", default=[], help="alternative file for the first bot (repeatable)")
    ap.add_argument("--set", action="append", default=[], help="KEY=V override applied to the first bot in every config")
    ap.add_argument("--sweep", action="append", default=[], help="KEY=v1,v2,... one config per value (repeatable)")
    a = ap.parse_args()

    base_over = {k: value(v) for k, v in (s.split("=", 1) for s in a.set)}
    test, rest = a.bots[0], a.bots[1:]
    others = [(Path(p).stem, source(p, {})) for p in rest]
    stem0 = Path(test).stem
    configs = [("baseline", stem0, [(stem0, source(test, base_over))] + others)]
    for alt in a.vs:
        s = Path(alt).stem
        configs.append((f"vs {s}", s, [(s, source(alt, base_over))] + others))
    for sw in a.sweep:
        key, vals = sw.split("=", 1)
        for v in vals.split(","):
            s = safe(f"{stem0}__{key}_{v}")
            configs.append((f"{key}={v}", s, [(s, source(test, {**base_over, key: value(v)}))] + others))

    jobs = [(ci_, seed) for ci_ in range(len(configs)) for seed in range(1, a.seeds + 1)]
    print(f"{len(configs)} configs x {a.seeds} seeds x {a.hands} hands = {len(jobs)} matches on Modal…", flush=True)
    t0 = time.time()
    results = {}
    with modal.enable_output(), app.run():
        outs = run_match.starmap([(configs[c][2], s, a.hands, a.variant, a.time_limit) for c, s in jobs],
                                 order_outputs=True, return_exceptions=True)
        outs = list(outs)
        for (c, s), out in zip(jobs, outs):
            if isinstance(out, BaseException):
                print(f"[{configs[c][0]} seed {s}] failed: {out!r}", file=sys.stderr)
                continue
            r = parse(out)
            if not r:
                print(f"[{configs[c][0]} seed {s}] no results:\n{out[-600:]}", file=sys.stderr)
            results[(c, s)] = r
    print(f"done in {time.time() - t0:.0f}s\n")

    base = [results.get((0, s)) for s in range(1, a.seeds + 1)]
    runs = [r for r in base if r]
    names = {n for r in runs for n in r}
    print(f"baseline ({a.variant}{', ' + str(base_over) if base_over else ''}): {len(runs)} seeds")
    print(f"{'bot':28s} {'bb/100':>9s} {'±95%':>8s} {'timeouts':>9s} {'errors':>7s}")
    for n in sorted(names, key=lambda n: -st.mean(r[n][0] for r in runs if n in r)):
        xs = [r[n][0] for r in runs if n in r]
        m, h = ci(xs)
        print(f"{n:28s} {m:9.1f} {h:8.1f} {sum(r[n][1] for r in runs if n in r):9d} "
              f"{sum(r[n][2] for r in runs if n in r):7d}")

    if len(configs) > 1:
        print(f"\npaired vs baseline {stem0} (same seeds and seats):")
        print(f"{'config':28s} {'Δ bb/100':>9s} {'±95%':>8s} {'abs':>8s} {'seeds':>6s} {'timeouts':>9s}")
        for c in range(1, len(configs)):
            label, s, _ = configs[c]
            d, absv, to = [], [], 0
            for seed in range(1, a.seeds + 1):
                r1, r2 = results.get((0, seed)), results.get((c, seed))
                if r1 and r2 and stem0 in r1 and s in r2:
                    d.append(r2[s][0] - r1[stem0][0])
                    absv.append(r2[s][0])
                    to += r2[s][1]
            if d:
                m, h = ci(d)
                print(f"{label:28s} {m:+9.1f} {h:8.1f} {st.mean(absv):8.1f} {len(d):6d} {to:9d}")


if __name__ == "__main__":
    main()
