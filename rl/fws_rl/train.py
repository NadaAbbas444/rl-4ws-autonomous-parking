"""Train a parking policy.

    python -m fws_rl.train --algo sac --timesteps 2000000 --name sac_4ws
    python -m fws_rl.train --front-only --name sac_front_only   # ablation baseline
    python -m fws_rl.train --vio-noise --name sac_4ws_vio        # robust to VIO drift
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from .config_io import default_vehicle, save_run_config
from .observation import ObsConfig
from .parking_env import EnvConfig, FourWSParkingEnv


class CurriculumCallback(BaseCallback):
    """Success-gated curriculum.

    Every ``check_every`` env steps, raise the difficulty by ``step_up`` if the training
    success rate over the last ``window`` episodes is above ``promote``. Lower it if the
    rate falls below ``demote``. Difficulty also moves the start pose away from the slot
    and tightens the success tolerances (see EnvConfig).
    """

    def __init__(self, start: float, window: int = 200, promote: float = 0.6, demote: float = 0.15,
                 step_up: float = 0.05, check_every: int = 10_000):
        super().__init__()
        self.level = start
        self.window, self.promote, self.demote = window, promote, demote
        self.step_up, self.check_every = step_up, check_every
        self.results: deque[bool] = deque(maxlen=window)
        self._last_check = 0

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_difficulty", self.level)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.results.append(bool(info.get("is_success", False)))
        if self.num_timesteps - self._last_check >= self.check_every and len(self.results) >= self.window // 2:
            self._last_check = self.num_timesteps
            rate = float(np.mean(self.results))
            new = self.level
            if rate > self.promote:
                new = min(1.0, self.level + self.step_up)
            elif rate < self.demote:
                new = max(0.0, self.level - self.step_up / 2)
            if new != self.level:
                self.level = new
                self.results.clear()
                self.training_env.env_method("set_difficulty", new)
            self.logger.record("curriculum/difficulty", self.level)
            self.logger.record("curriculum/train_success", rate)
        return True


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", choices=["street", "lot"], default=None, help="restrict layouts")
    ap.add_argument("--front-only", action="store_true", help="lock the rear axle (ablation)")
    ap.add_argument("--vio-noise", action="store_true", help="inject VIO-like pose noise and drift")
    ap.add_argument("--curriculum-start", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", default=None, help="checkpoint .zip to continue from (same run dir)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    name = args.name or f"{args.algo}_{'front' if args.front_only else '4ws'}_s{args.seed}"
    run_dir = Path(args.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    p = default_vehicle()
    cfg = EnvConfig(layout_family=args.family, front_only=args.front_only,
                    difficulty=args.curriculum_start, near_start_floor=0.15)
    if args.vio_noise:
        cfg = replace(cfg, pose_noise_std=0.005, yaw_noise_std=0.01, drift_per_m=0.01)
    ocfg = ObsConfig()
    save_run_config(run_dir / "config.json", p, cfg, ocfg, {"algo": args.algo, "seed": args.seed})

    def make():
        return FourWSParkingEnv(p, cfg, ocfg)

    venv = make_vec_env(make, n_envs=args.n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None)
    eval_env = make_vec_env(lambda: FourWSParkingEnv(p, replace(cfg, difficulty=1.0, near_start_floor=0.0), ocfg),
                            n_envs=1, seed=args.seed + 1000)

    common = dict(verbose=1, seed=args.seed, device=args.device, tensorboard_log=str(run_dir / "tb"))
    algo_cls = SAC if args.algo == "sac" else PPO
    if args.resume:
        model = algo_cls.load(args.resume, env=venv, device=args.device,
                              tensorboard_log=str(run_dir / "tb"), verbose=1)
        print(f"resumed from {args.resume} at {model.num_timesteps} steps")
        if args.algo == "sac":
            # the replay buffer is not checkpointed: refill it before updating again
            model.gradient_steps = max(1, args.n_envs // 2)
            model.learning_starts = model.num_timesteps + 10_000
    elif args.algo == "sac":
        model = SAC("MlpPolicy", venv, learning_rate=3e-4, buffer_size=1_000_000, batch_size=256,
                    gamma=0.99, tau=0.005, learning_starts=10_000, train_freq=1,
                    gradient_steps=max(1, args.n_envs // 2),
                    policy_kwargs=dict(net_arch=[256, 256, 256]), **common)
    else:
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=1024, n_epochs=10, gamma=0.99,
                    gae_lambda=0.95, learning_rate=3e-4, ent_coef=0.0, clip_range=0.2,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), **common)

    eval_cb = EvalCallback(eval_env, n_eval_episodes=50, eval_freq=max(50_000 // args.n_envs, 1),
                           best_model_save_path=str(run_dir), log_path=str(run_dir / "eval"),
                           deterministic=True)
    callbacks = [
        CurriculumCallback(args.curriculum_start),
        CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1), save_path=str(run_dir / "checkpoints")),
        eval_cb,
    ]
    prev_evals = run_dir / "eval" / "evaluations.npz"
    if args.resume and prev_evals.exists():
        # keep the earlier history and best score so best_model.zip is only replaced by a better one
        with np.load(prev_evals) as ev:
            eval_cb.evaluations_timesteps = ev["timesteps"].tolist()
            eval_cb.evaluations_results = ev["results"].tolist()
            eval_cb.evaluations_length = ev["ep_lengths"].tolist()
            if "successes" in ev:
                eval_cb.evaluations_successes = ev["successes"].tolist()
            eval_cb.best_mean_reward = float(ev["results"].mean(axis=1).max())
    remaining = max(args.timesteps - model.num_timesteps, 0)
    model.learn(total_timesteps=remaining, callback=callbacks, progress_bar=False,
                reset_num_timesteps=not args.resume)
    model.save(run_dir / "final_model")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
