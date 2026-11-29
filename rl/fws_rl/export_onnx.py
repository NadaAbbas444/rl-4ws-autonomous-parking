"""Export the deterministic actor to ONNX for the ROS 2 policy node.

    python -m fws_rl.export_onnx runs/sac_4ws_s0

Writes ``policy.onnx`` (input ``obs`` [B, obs_dim] -> output ``action`` [B, 3] in
[-1, 1]) next to the run's ``config.json``; the node needs both files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config_io import load_run_config
from .evaluate import load_model


class _Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        return torch.clamp(self.policy._predict(obs, deterministic=True), -1.0, 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--model", default="best_model")
    a = ap.parse_args(argv)

    _, _, ocfg, _ = load_run_config(a.run_dir / "config.json")
    model = load_model(a.run_dir, a.model)
    actor = _Actor(model.policy).eval()
    dummy = torch.zeros(1, ocfg.dim)
    out = a.run_dir / "policy.onnx"
    torch.onnx.export(actor, dummy, out, input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17)

    # parity check against SB3
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        obs = np.random.default_rng(0).uniform(-1, 1, (16, ocfg.dim)).astype(np.float32)
        ref = np.stack([model.predict(o, deterministic=True)[0] for o in obs])
        got = sess.run(["action"], {"obs": obs})[0]
        print(f"onnx parity max|diff| = {np.abs(ref - got).max():.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped parity check")
    print(f"exported {out}")


if __name__ == "__main__":
    main()
