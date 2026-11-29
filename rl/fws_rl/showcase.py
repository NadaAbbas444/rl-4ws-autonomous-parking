"""Showcase animations: the same scene driven by each policy, stacked top/bottom.

    python -m fws_rl.showcase --runs runs/sac_4ws_s0 runs/sac_front_s0 --out ../results/showcase

For each scenario, picks the first seed on which the first run parks (so the clip
shows the intended manoeuvre), then renders every run on that same scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import load_model
from .progress import demo_gif, rollout

# name, family, gap factor (street: x car length, lot: x car width), description
SCENARIOS = [
    ("tight_parallel", "street", 1.5, "Tight parallel gap: 1.5x the car length"),
    ("parallel", "street", 1.8, "Parallel gap: 1.8x the car length"),
    ("narrow_bay", "lot", 1.6, "Narrow perpendicular bay: 1.6x the car width"),
    ("wide_bay", "lot", 2.4, "Wide gap, both slot types fit: 2.4x the car width"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed0", type=int, default=30_000)
    ap.add_argument("--tries", type=int, default=40)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    lead = load_model(a.runs[0], "best_model")
    meta = []
    for name, fam, gap, desc in SCENARIOS:
        seed = a.seed0
        for k in range(a.tries):
            info = rollout(a.runs[0], fam, a.seed0 + k, gap_factor=gap, render=False, model=lead)
            if info["is_success"]:
                seed = a.seed0 + k
                break
        demo_gif(a.runs, fam, seed, a.out / f"{name}.gif", gap_factor=gap)
        meta.append({"name": name, "family": fam, "gap_factor": gap, "seed": seed, "title": desc})
        print(f"{name}: seed {seed}")
    (a.out / "scenarios.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
