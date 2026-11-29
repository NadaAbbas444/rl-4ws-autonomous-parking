"""Evaluate a trained policy and report the metrics that matter for 4WS parking.

    python -m fws_rl.evaluate runs/sac_4ws_s0 --episodes 200 --gif runs/sac_4ws_s0/demo.gif

Reports success / collision rate per layout family, which manoeuvre type the
policy chose as a function of gap size, steering-mode usage (counter-phase,
in-phase/crab, front-only), gear changes and time to park.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config_io import load_run_config
from .parking_env import FourWSParkingEnv


def load_model(run_dir: Path, which: str):
    from stable_baselines3 import PPO, SAC

    *_, meta = load_run_config(run_dir / "config.json")
    algo = SAC if meta.get("algo", "sac") == "sac" else PPO
    return algo.load(run_dir / f"{which}.zip", device="cpu")


def run(run_dir: Path, episodes: int, which: str, seed: int, family: str | None, gif: Path | None):
    p, cfg, ocfg, _ = load_run_config(run_dir / "config.json")
    from dataclasses import replace

    cfg = replace(cfg, difficulty=1.0, near_start_floor=0.0, layout_family=family or cfg.layout_family)
    env = FourWSParkingEnv(p, cfg, ocfg, render_mode="rgb_array" if gif else None)
    model = load_model(run_dir, which)

    rows, frames = [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done, ret = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            done = term or trunc
            if gif and ep == 0:
                frames.append(env.render())
        modes = info["mode_counts"]
        total = max(sum(modes.values()), 1)
        rows.append({
            "episode": ep,
            "family": info["family"],
            "gap_over_length": info["gap"] / p.body_length,
            "valid_goals": "+".join(sorted(set(info["valid_goals"]))),
            "chosen": info["goal_kind"],
            "success": int(info["is_success"]),
            "collision": int(info["collision"]),
            "steps": info["steps"],
            "time_s": info["steps"] * cfg.dt,
            "gear_changes": info["gear_changes"],
            "return": ret,
            **{f"frac_{m}": modes.get(m, 0) / total
               for m in ("counter_phase", "in_phase", "front_only", "rear_only", "straight")},
        })

    out = run_dir / f"eval_{which}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{episodes} episodes  ->  {out}")
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    for fam, rs in sorted(by_fam.items()):
        ok = [r for r in rs if r["success"]]
        print(f"  {fam:7s} n={len(rs):4d}  success={np.mean([r['success'] for r in rs]):.1%}  "
              f"collision={np.mean([r['collision'] for r in rs]):.1%}  "
              f"time={np.mean([r['time_s'] for r in ok]) if ok else float('nan'):.1f}s  "
              f"gears={np.mean([r['gear_changes'] for r in ok]) if ok else float('nan'):.1f}")
    both = [r for r in rows if r["success"] and "+" in r["valid_goals"]]
    if both:
        print(f"  choice when both types fit: {dict(Counter(r['chosen'] for r in both))}")
    ok = [r for r in rows if r["success"]]
    if ok:
        print("  steering-mode share (successful episodes): " + ", ".join(
            f"{m}={np.mean([r['frac_' + m] for r in ok]):.0%}"
            for m in ("counter_phase", "in_phase", "front_only")))

    if gif and frames:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter

        fig = plt.figure(figsize=(8, 4), dpi=100)
        im = plt.imshow(frames[0])
        plt.axis("off")
        anim = FuncAnimation(fig, lambda i: im.set_data(frames[i]), frames=len(frames))
        anim.save(gif, writer=PillowWriter(fps=int(1 / cfg.dt)))
        print(f"  gif -> {gif}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--model", default="best_model", help="best_model | final_model")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--family", choices=["street", "lot"], default=None)
    ap.add_argument("--gif", type=Path, default=None)
    a = ap.parse_args(argv)
    run(a.run_dir, a.episodes, a.model, a.seed, a.family, a.gif)


if __name__ == "__main__":
    main()
