# Training image: pure-Python 4WS parking env + Stable-Baselines3.
# CPU PyTorch by default: SAC/PPO with small MLPs train as fast on CPU as on a
# laptop GPU and keep the image ~1.5 GB. Build with --build-arg TORCH_INDEX=cu121
# for CUDA.
FROM python:3.10-slim

ARG TORCH_INDEX=cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg

RUN pip install --extra-index-url https://download.pytorch.org/whl/${TORCH_INDEX} "torch==2.5.1+${TORCH_INDEX}" \
 && pip install "numpy>=1.24,<2" "gymnasium==1.0.0" "stable-baselines3==2.4.1" \
        tensorboard matplotlib onnx onnxruntime pytest

WORKDIR /workspace/rl
ENV PYTHONPATH=/workspace/rl
CMD ["bash"]
