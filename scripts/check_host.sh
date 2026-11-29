#!/usr/bin/env bash
# Checks the host prerequisites for running the stack in Docker. Changes nothing.
set -u
ok()   { printf '  \033[32m✔\033[0m %s\n' "$1"; }
bad()  { printf '  \033[31m✘\033[0m %s\n      -> %s\n' "$1" "$2"; FAIL=1; }
FAIL=0

echo "Host checks"
command -v docker >/dev/null && ok "docker $(docker --version | awk '{print $3}' | tr -d ,)" \
  || bad "docker not found" "install Docker Engine"
docker compose version >/dev/null 2>&1 && ok "docker compose plugin" \
  || bad "docker compose plugin missing" "sudo apt install docker-compose-v2"
docker info 2>/dev/null | grep -q 'nvidia' && ok "NVIDIA runtime registered in Docker" \
  || bad "NVIDIA runtime not registered" "sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
if docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L >/dev/null 2>&1; then ok "GPU visible inside containers"
else bad "GPU not visible inside containers" "fix the NVIDIA runtime (above), then retry"; fi

root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
free_gb=$(df -BG --output=avail "$(dirname "$root")" | tail -1 | tr -dc 0-9)
if [ "${free_gb:-0}" -ge 80 ]; then ok "${free_gb} GB free for Docker images"
else bad "only ${free_gb} GB free on the Docker disk (Isaac Sim needs ~80 GB incl. caches)" \
  "free space; 'docker system df' shows reclaimable images"; fi

vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$vram" ] && { [ "$vram" -ge 8000 ] && ok "GPU VRAM ${vram} MiB" \
  || bad "GPU VRAM ${vram} MiB" "Isaac Sim needs >= 8 GB"; }

exit $FAIL
