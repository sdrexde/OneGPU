"""ComfyUI API workflows (image, edit, music, video) and a tiny ComfyUI client.

Model file names come from the [models.*] sections of config.toml; the graph
structures follow ComfyUI's official workflow templates.
"""

from __future__ import annotations

import random
import time
import uuid

import requests

# ---------------------------------------------------------------------------
# defaults (overridable per [models.*] section)
# ---------------------------------------------------------------------------
IMAGE_DEFAULTS = {"unet": "z_image_turbo_int8_convrot.safetensors", "clip": "qwen_3_4b_fp8_mixed.safetensors",
                  "vae": "ae.safetensors"}
EDIT_DEFAULTS = {"unet": "flux-2-klein-4b.safetensors", "clip": "qwen_3_4b_fp8_mixed.safetensors",
                 "vae": "flux2-vae.safetensors"}
MUSIC_DEFAULTS = {"unet": "acestep_v1.5_turbo.safetensors", "clip1": "qwen_0.6b_ace15.safetensors",
                  "clip2": "qwen_1.7b_ace15.safetensors", "vae": "ace_1.5_vae.safetensors"}
VIDEO_DEFAULTS = {"unet_high": "Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf",
                  "unet_low": "Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf",
                  "lora_high": "wan22_i2v_lightx2v_4step_HIGH.safetensors",
                  "lora_low": "wan22_i2v_lightx2v_4step_LOW.safetensors",
                  "text_encoder": "umt5-xxl-encoder-Q5_K_M.gguf", "vae": "wan_2.1_vae.safetensors",
                  "gguf": True}
# Wan's recommended negative prompt (from the official template)
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
                "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
                "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def resolve_seed(seed: int | None) -> int:
    return random.randint(0, 2**31 - 1) if seed is None or seed < 0 else seed


def _m(section: dict, defaults: dict) -> dict:
    return {**defaults, **{k: v for k, v in section.items() if k != "enabled"}}


# ---------------------------------------------------------------------------
# Image: Z-Image Turbo (text-to-image and classic img2img, optional LoRA)
# ---------------------------------------------------------------------------
def _image_loaders(m: dict, lora_name: str, lora_strength: float) -> tuple[dict, list]:
    nodes = {
        "62": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": "lumina2", "device": "default"}},
        "63": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "66": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
    }
    model_src, clip_src = ["66", 0], ["62", 0]
    if lora_name:
        nodes["75"] = {"class_type": "LoraLoader", "inputs": {
            "model": model_src, "clip": clip_src, "lora_name": lora_name,
            "strength_model": lora_strength, "strength_clip": lora_strength}}
        model_src, clip_src = ["75", 0], ["75", 1]
    nodes["70"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model_src, "shift": 3}}
    return nodes, clip_src


def text_to_image(models: dict, prompt, negative, width, height, steps, cfg, seed, prefix,
                  lora_name="", lora_strength=1.0) -> dict:
    m = _m(models, IMAGE_DEFAULTS)
    wf, clip = _image_loaders(m, lora_name, lora_strength)
    wf.update({
        "67": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": prompt}},
        "71": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": negative}},
        "68": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "69": {"class_type": "KSampler", "inputs": {
            "model": ["70", 0], "positive": ["67", 0], "negative": ["71", 0], "latent_image": ["68", 0],
            "seed": resolve_seed(seed), "steps": steps, "cfg": cfg,
            "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "65": {"class_type": "VAEDecode", "inputs": {"samples": ["69", 0], "vae": ["63", 0]}},
        "99": {"class_type": "SaveImage", "inputs": {"images": ["65", 0], "filename_prefix": prefix}},
    })
    return wf


def img2img(models: dict, prompt, image_name, denoise, steps, cfg, seed, prefix,
            lora_name="", lora_strength=1.0) -> dict:
    m = _m(models, IMAGE_DEFAULTS)
    wf, clip = _image_loaders(m, lora_name, lora_strength)
    wf.update({
        "67": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": prompt}},
        "71": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": ""}},
        "80": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "81": {"class_type": "VAEEncode", "inputs": {"pixels": ["80", 0], "vae": ["63", 0]}},
        "69": {"class_type": "KSampler", "inputs": {
            "model": ["70", 0], "positive": ["67", 0], "negative": ["71", 0], "latent_image": ["81", 0],
            "seed": resolve_seed(seed), "steps": steps, "cfg": cfg,
            "sampler_name": "res_multistep", "scheduler": "simple", "denoise": denoise}},
        "65": {"class_type": "VAEDecode", "inputs": {"samples": ["69", 0], "vae": ["63", 0]}},
        "99": {"class_type": "SaveImage", "inputs": {"images": ["65", 0], "filename_prefix": prefix}},
    })
    return wf


# ---------------------------------------------------------------------------
# Edit: FLUX.2 Klein - the input image goes in as a *reference* (ReferenceLatent),
# so the instruction is followed while the rest of the picture stays intact.
# Template: image_flux2_klein_image_edit_4b_distilled
# ---------------------------------------------------------------------------
def flux2_edit(models: dict, prompt, image_name, steps, cfg, seed, prefix, megapixels=1.0) -> dict:
    m = _m(models, EDIT_DEFAULTS)
    return {
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": "flux2", "device": "default"}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "12": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "13": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "14": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["13", 0], "upscale_method": "nearest-exact",
               "megapixels": megapixels, "resolution_steps": 1}},
        "15": {"class_type": "GetImageSize", "inputs": {"image": ["14", 0]}},
        "16": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": ["15", 0], "height": ["15", 1], "batch_size": 1}},
        "17": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": ["15", 0], "height": ["15", 1]}},
        "18": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": prompt}},
        "19": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["18", 0]}},
        "20": {"class_type": "VAEEncode", "inputs": {"pixels": ["14", 0], "vae": ["11", 0]}},
        "21": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["18", 0], "latent": ["20", 0]}},
        "22": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["19", 0], "latent": ["20", 0]}},
        "23": {"class_type": "CFGGuider", "inputs": {"model": ["12", 0], "positive": ["21", 0], "negative": ["22", 0], "cfg": cfg}},
        "24": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": resolve_seed(seed)}},
        "26": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["25", 0], "guider": ["23", 0],
               "sampler": ["24", 0], "sigmas": ["17", 0], "latent_image": ["16", 0]}},
        "27": {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["11", 0]}},
        "28": {"class_type": "SaveImage", "inputs": {"images": ["27", 0], "filename_prefix": prefix}},
    }


# ---------------------------------------------------------------------------
# Music: ACE-Step 1.5 Turbo, instrumental (template audio_ace_step_1_5_split)
# ---------------------------------------------------------------------------
def music(models: dict, tags, seconds, bpm, seed, keyscale, steps, prefix) -> dict:
    m = _m(models, MUSIC_DEFAULTS)
    seed = resolve_seed(seed)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": m["clip1"], "clip_name2": m["clip2"],
              "type": "ace", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "5": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
              "clip": ["2", 0], "tags": tags, "lyrics": "[Instrumental]", "seed": seed, "bpm": bpm,
              "duration": float(seconds), "timesignature": "4", "language": "en", "keyscale": keyscale,
              "generate_audio_codes": True, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9,
              "top_k": 0, "min_p": 0.0}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": float(seconds), "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
              "latent_image": ["7", 0], "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler",
              "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveAudioMP3", "inputs": {"audio": ["9", 0], "filename_prefix": prefix, "quality": "V0"}},
    }


# ---------------------------------------------------------------------------
# Video: Wan 2.2 I2V A14B + Lightx2v 4-step LoRAs (template video_wan2_2_14B_i2v).
# Two experts: high-noise for steps 0-2, low-noise for 2-4. cfg 1, shift 5, 16 fps.
# gguf=true uses ComfyUI-GGUF loaders (needed to fit 12 GB cards).
# ---------------------------------------------------------------------------
def wan_i2v(models: dict, prompt, image_name, width, height, length, seed, prefix) -> dict:
    m = _m(models, VIDEO_DEFAULTS)
    if m["gguf"]:
        unet = lambda name: {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": name}}  # noqa: E731
        clip = {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": m["text_encoder"], "type": "wan"}}
    else:
        unet = lambda name: {"class_type": "UNETLoader", "inputs": {"unet_name": name, "weight_dtype": "default"}}  # noqa: E731
        clip = {"class_type": "CLIPLoader", "inputs": {"clip_name": m["text_encoder"], "type": "wan", "device": "default"}}

    def sampler(model, latent, add_noise, seed_, start, end, leftover):
        return {"class_type": "KSamplerAdvanced", "inputs": {
            "model": model, "add_noise": add_noise, "noise_seed": seed_, "steps": 4, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["12", 0], "negative": ["12", 1],
            "latent_image": latent, "start_at_step": start, "end_at_step": end,
            "return_with_leftover_noise": leftover}}

    return {
        "1": unet(m["unet_high"]),
        "2": unet(m["unet_low"]),
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": m["lora_high"], "strength_model": 1.0}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": m["lora_low"], "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
        "7": clip,
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": WAN_NEGATIVE}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0],
               "width": width, "height": height, "length": length, "batch_size": 1, "start_image": ["11", 0]}},
        "13": sampler(["5", 0], ["12", 2], "enable", resolve_seed(seed), 0, 2, "enable"),
        "14": sampler(["6", 0], ["13", 0], "disable", 0, 2, 10000, "disable"),
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["10", 0]}},
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "fps": 16}},
        "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": prefix,
               "format": "mp4", "codec": "h264"}},
    }


# ---------------------------------------------------------------------------
# ComfyUI client
# ---------------------------------------------------------------------------
class ComfyClient:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def run(self, workflow: dict, timeout: float = 300, kind: str = "images") -> dict:
        """Queue a workflow, wait for it and return the first output reference of `kind`
        ('images' also covers videos saved by SaveVideo, 'audio' for SaveAudio*)."""
        r = requests.post(f"{self.url}/prompt", json={"prompt": workflow, "client_id": str(uuid.uuid4())}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected the workflow: {r.text[:500]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + timeout
        while time.time() < deadline:
            entry = requests.get(f"{self.url}/history/{pid}", timeout=10).json().get(pid)
            if entry:
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI generation failed: {entry['status']}")
                for out in entry.get("outputs", {}).values():
                    if out.get(kind):
                        return out[kind][0]
            time.sleep(1.5)
        raise TimeoutError(f"ComfyUI did not finish within {timeout}s (prompt_id={pid})")

    def fetch(self, ref: dict) -> bytes:
        r = requests.get(f"{self.url}/view", params=ref, timeout=60)
        r.raise_for_status()
        return r.content

    def upload(self, data: bytes, name: str) -> str:
        r = requests.post(f"{self.url}/upload/image", files={"image": (name, data, "image/png")},
                          data={"overwrite": "true"}, timeout=60)
        r.raise_for_status()
        return r.json()["name"]

    @staticmethod
    def path(ref: dict) -> str:
        sub = ref.get("subfolder", "")
        return f"{sub}/{ref['filename']}" if sub else ref["filename"]
