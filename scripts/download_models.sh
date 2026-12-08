#!/usr/bin/env bash
# Downloads the ComfyUI models OneGPU uses into a ComfyUI "models" folder.
# Resumable (curl -C -) and idempotent: files that already have the right size are skipped.
#
#   scripts/download_models.sh /path/to/ComfyUI/models [image] [edit] [video] [music]
#
# Without feature names everything is downloaded (~47 GB). Sizes are chosen for 12 GB cards.
set -euo pipefail

MODELS="${1:?usage: $0 /path/to/ComfyUI/models [image] [edit] [video] [music]}"
shift || true
WANT="${*:-image edit video music}"
HF=https://huggingface.co

# feature  subfolder  url
MANIFEST="
image diffusion_models $HF/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors
image text_encoders    $HF/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors
image vae              $HF/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors
edit  diffusion_models $HF/Comfy-Org/Flux-2-Klein-4B/resolve/main/split_files/diffusion_models/flux-2-klein-4b.safetensors
edit  text_encoders    $HF/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors
edit  vae              $HF/Comfy-Org/Flux-2-Klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors
music diffusion_models $HF/Comfy-Org/ACE-Step-1.5/resolve/main/split_files/diffusion_models/acestep_v1.5_turbo.safetensors
music text_encoders    $HF/Comfy-Org/ACE-Step-1.5/resolve/main/split_files/text_encoders/qwen_0.6b_ace15.safetensors
music text_encoders    $HF/Comfy-Org/ACE-Step-1.5/resolve/main/split_files/text_encoders/qwen_1.7b_ace15.safetensors
music vae              $HF/Comfy-Org/ACE-Step-1.5/resolve/main/split_files/vae/ace_1.5_vae.safetensors
video unet             $HF/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf
video unet             $HF/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf
video text_encoders    $HF/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q5_K_M.gguf
video vae              $HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
video loras            $HF/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors|wan22_i2v_lightx2v_4step_HIGH.safetensors
video loras            $HF/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors|wan22_i2v_lightx2v_4step_LOW.safetensors
"

echo "$MANIFEST" | while read -r feature sub spec; do
  [ -z "${feature:-}" ] && continue
  case " $WANT " in *" $feature "*) ;; *) continue ;; esac
  url="${spec%%|*}"; name="${spec#*|}"; [ "$name" = "$spec" ] && name="$(basename "$url")"
  dest="$MODELS/$sub/$name"
  mkdir -p "$MODELS/$sub"
  remote=$(curl -sIL "$url" | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" = "$remote" ]; then
    echo "ok    $sub/$name"; continue
  fi
  echo "load  $sub/$name ($((remote/1024/1024)) MB)"
  curl -fL --retry 5 -C - -o "$dest" "$url"
done
echo "done."
