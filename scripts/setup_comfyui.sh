#!/usr/bin/env bash
# Creates the ComfyUI Docker container OneGPU controls (NVIDIA GPU, port 8188) and
# installs the ComfyUI-GGUF custom node needed for the 12 GB video setup.
#
#   scripts/setup_comfyui.sh /opt/comfyui        # base dir for persistent storage
#
# Needs: docker + NVIDIA Container Toolkit. The container is created stopped -
# OneGPU starts it when you switch to "comfyui" or "video".
set -euo pipefail

BASE="${1:-/opt/comfyui}"
NAME="${COMFYUI_CONTAINER:-comfyui}"
IMAGE="${COMFYUI_IMAGE:-yanwk/comfyui-boot:cu130-slim-v2}"

mkdir -p "$BASE"/{storage-models/models,storage-models/hf-hub,storage-models/torch-hub,storage-user/input,storage-user/output,storage-user/user-profile,storage-user/user-scripts,storage-nodes/custom_nodes,storage-nodes/dot-local,storage-cache/dot-cache,storage-cache/dot-config,storage-datasets}

if [ ! -d "$BASE/storage-nodes/custom_nodes/ComfyUI-GGUF" ]; then
  git clone --depth 1 https://github.com/city96/ComfyUI-GGUF "$BASE/storage-nodes/custom_nodes/ComfyUI-GGUF"
fi

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "Container '$NAME' already exists - leaving it as it is."
else
  docker create --name "$NAME" --gpus all -p 8188:8188 --restart unless-stopped \
    -e CLI_ARGS= -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$BASE/storage-models/models:/root/ComfyUI/models" \
    -v "$BASE/storage-models/hf-hub:/root/.cache/huggingface/hub" \
    -v "$BASE/storage-models/torch-hub:/root/.cache/torch/hub" \
    -v "$BASE/storage-user/input:/root/ComfyUI/input" \
    -v "$BASE/storage-user/output:/root/ComfyUI/output" \
    -v "$BASE/storage-user/user-profile:/root/ComfyUI/user" \
    -v "$BASE/storage-user/user-scripts:/root/user-scripts" \
    -v "$BASE/storage-nodes/custom_nodes:/root/ComfyUI/custom_nodes" \
    -v "$BASE/storage-nodes/dot-local:/root/.local" \
    -v "$BASE/storage-cache/dot-cache:/root/.cache" \
    -v "$BASE/storage-cache/dot-config:/root/.config" \
    -v "$BASE/storage-datasets:/root/ComfyUI/datasets" \
    "$IMAGE"
  echo "Container '$NAME' created."
fi

# Python dependency of ComfyUI-GGUF, installed into the persistent ~/.local of the container
docker start "$NAME" >/dev/null
for _ in $(seq 1 90); do curl -s -o /dev/null http://127.0.0.1:8188/system_stats && break; sleep 2; done
docker exec "$NAME" sh -c 'pip install --user -q "gguf>=0.13.0" sentencepiece protobuf'
docker restart "$NAME" >/dev/null
for _ in $(seq 1 90); do curl -s -o /dev/null http://127.0.0.1:8188/system_stats && break; sleep 2; done
docker stop "$NAME" >/dev/null
echo "ComfyUI ready (stopped). Models go to $BASE/storage-models/models - see scripts/download_models.sh"
