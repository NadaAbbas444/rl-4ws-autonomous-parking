"""Progress snapshot while training runs: learning curves + side-by-side demo GIFs.

    python -m fws_rl.progress --runs runs/sac_4ws_s0 runs/sac_front_s0 --out ../results/progress

Writes (and overwrites) in --out:
  curves.png            eval success rate and curriculum level vs training steps
  demo_<family>.gif     each run's current best_model on the same fixed scene
  status.md             one-line-per-run text summary
Light on CPU: a few short episodes, every second frame rendered.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config_io import load_run_config  # noqa: E402
from .evaluate import load_model  # noqa: E402
from .parking_env import FourWSParkingEnv  # noqa: E402

LABELS = {"sac_4ws_s0": "4WS (front + rear steering)", "sac_front_s0": "front steering only"}
COLORS = {"sac_4ws_s0": "#4f8ff7", "sac_front_s0": "#f08a4b"}


def label(run: Path) -> str:
    return LABELS.get(run.name, run.name)


def color(run: Path) -> str:
    return COLORS.get(run.name, "0.4")


def read_curriculum(log: Path) -> tuple[np.ndarray, np.ndarray]:
    steps, levels, pending = [], [], None
    if not log.exists():
        return np.array([]), np.array([])
    for line in log.read_text(errors="ignore").splitlines():
        if m := re.match(r"\|\s+difficulty\s+\|\s+([\d.e+-]+)", line):
            pending = float(m.group(1))
        elif (m := re.match(r"\|\s+total_timesteps\s+\|\s+(\d+)", line)) and pending is not None:
            steps.append(int(m.group(1)))
            levels.append(pending)
            pending = None
    return np.array(steps), np.array(levels)


def read_evals(run: Path):
    f = run / "eval" / "evaluations.npz"
    if not f.exists():
        return None
    with np.load(f) as ev:
        return ev["timesteps"], ev["successes"].mean(axis=1)


def plot_curves(runs: list[Path], out: Path) -> list[str]:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), dpi=110)
    lines = []
    for run in runs:
        ev = read_evals(run)
        if ev is not None:
            t, s = ev
            a1.plot(t / 1e6, 100 * s, color=color(run), lw=1, alpha=0.35)
            k = min(5, len(s))
            smooth = np.convolve(s, np.ones(k) / k, mode="valid")
            a1.plot(t[k - 1:] / 1e6, 100 * smooth, color=color(run), lw=2.2, label=label(run))
            lines.append(f"- **{label(run)}**: {t[-1] / 1e6:.2f}M steps, eval success "
                         f"{100 * s[-1]:.0f}% (best {100 * s.max():.0f}%)")
        st, lv = read_curriculum(run / "train.log")
        if len(st):
            a2.step(st / 1e6, lv, where="post", color=color(run), lw=2, label=label(run))
    a1.set(title="Parking success on the full task (eval, 50 episodes)", xlabel="training steps [M]",
           ylabel="success [%]", ylim=(-2, 102))
    a2.set(title="Curriculum level (1 = full task)", xlabel="training steps [M]", ylim=(-0.03, 1.05))
    for a in (a1, a2):
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return lines


def rollout(run: Path, family: str, seed: int, every: int = 2, gap_factor: float | None = None,
            render: bool = True, model=None):
    p, cfg, ocfg, _ = load_run_config(run / "config.json")
    cfg = replace(cfg, difficulty=1.0, near_start_floor=0.0, layout_family=family)
    env = FourWSParkingEnv(p, cfg, ocfg, render_mode="rgb_array" if render else None)
    model = model or load_model(run, "best_model")
    obs, info = env.reset(seed=seed, options={"gap_factor": gap_factor} if gap_factor else None)
    frames, done, i = [env.render()] if render else [], False, 0
    while not done:
        obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
        done = term or trunc
        i += 1
        if render and (i % every == 0 or done):
            frames.append(env.render())
    if not render:
        return info
    verdict = "PARKED" if info["is_success"] else ("COLLISION" if info["collision"] else "timeout")
    return frames, f"{verdict} ({info['goal_kind']}, {info['steps'] * cfg.dt:.1f}s)"


def demo_gif(runs: list[Path], family: str, seed: int, out: Path, gap_factor: float | None = None) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()

    clips = [(run, *rollout(run, family, seed, gap_factor=gap_factor)) for run in runs if (run / "best_model.zip").exists()]
    if not clips:
        return
    n = max(len(c[1]) for c in clips)
    images = []
    for i in range(n):
        tiles = []
        for run, frames, verdict in clips:
            f = Image.fromarray(frames[min(i, len(frames) - 1)])
            bar = Image.new("RGB", (f.width, 36), (20, 22, 26))
            text = label(run) + ("   ->  " + verdict if i >= len(frames) - 1 else "")
            ImageDraw.Draw(bar).text((10, 6), text, fill=color(run), font=font)
            tile = Image.new("RGB", (f.width, f.height + 36), "white")
            tile.paste(bar, (0, 0))
            tile.paste(f, (0, 36))
            tiles.append(tile)
        w = tiles[0].width
        canvas = Image.new("RGB", (w, sum(t.height for t in tiles)), (20, 22, 26))
        y = 0
        for t in tiles:
            canvas.paste(t, (0, y))
            y += t.height
        images.append(canvas.resize((canvas.width * 3 // 4, canvas.height * 3 // 4)))
    images += [images[-1]] * 10  # hold the final frame
    save_animation(images, out, frame_ms=200)


def save_animation(images, out: Path, frame_ms: int) -> None:
    """Small GIF (one shared palette, no dithering) + animated WebP next to it."""
    from PIL import Image

    small = [im.resize((im.width * 2 // 3, im.height * 2 // 3), Image.Resampling.LANCZOS) for im in images]
    pal = small[len(small) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    gif = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in small]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=frame_ms, loop=0, optimize=False)
    images[0].save(out.with_suffix(".webp"), save_all=True, append_images=images[1:], duration=frame_ms,
                   loop=0, quality=80, method=4)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    lines = plot_curves(a.runs, a.out / "curves.png")
    if not a.no_gif:
        for fam in ("street", "lot"):
            demo_gif(a.runs, fam, a.seed, a.out / f"demo_{fam}.gif")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    (a.out / "status.md").write_text(f"# Training progress ({stamp})\n\n" + "\n".join(lines) + "\n")
    print(f"[{stamp}] progress -> {a.out}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
