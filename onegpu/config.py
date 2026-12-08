"""Loads OneGPU's configuration (TOML) and derives the list of GPU modes."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Service:
    """A GPU workload managed as a systemd unit with an HTTP health endpoint
    (llama-server, a TTS server, ...)."""
    name: str
    label: str
    service: str
    url: str
    description: str = ""
    health_path: str = "/health"
    openai_api: bool = True
    link: str = ""
    startup_timeout: int = 240


@dataclass
class Config:
    bind: str = "127.0.0.1"
    port: int = 8189
    allowed_hosts: list[str] = field(default_factory=list)
    data_dir: Path = Path("data")
    gpu_name: str = ""

    comfyui_enabled: bool = True
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_container: str = "comfyui"
    comfyui_link: str = ""
    output_dir: Path = Path("output")
    lora_dir: Path = Path("loras")
    output_subfolder: str = "onegpu"

    ollama_enabled: bool = True
    ollama_service: str = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"

    services: list[Service] = field(default_factory=list)
    tts_service: str = ""  # name of a service that speaks the OneGPU TTS API (optional)

    image: dict = field(default_factory=dict)
    edit: dict = field(default_factory=dict)
    video: dict = field(default_factory=dict)
    music: dict = field(default_factory=dict)

    @property
    def modes(self) -> list[str]:
        m = []
        if self.comfyui_enabled:
            m.append("comfyui")
            if self.video.get("enabled"):
                m.append("video")
        if self.ollama_enabled:
            m.append("ollama")
        m += [s.name for s in self.services]
        return m

    @property
    def service_map(self) -> dict[str, Service]:
        return {s.name: s for s in self.services}

    def features(self) -> dict:
        return {
            "image": self.comfyui_enabled and bool(self.image.get("enabled", True)),
            "edit": self.comfyui_enabled and bool(self.edit.get("enabled", True)),
            "video": self.comfyui_enabled and bool(self.video.get("enabled")),
            "music": self.comfyui_enabled and bool(self.music.get("enabled")),
            "tts": bool(self.tts_service) and self.tts_service in self.service_map,
        }


def load(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("ONEGPU_CONFIG", "config.toml"))
    raw = tomllib.loads(path.read_text()) if path.is_file() else {}
    base = path.resolve().parent

    def p(value: str, default: str) -> Path:
        q = Path(value or default)
        return q if q.is_absolute() else (base / q)

    srv = raw.get("server", {})
    comfy = raw.get("comfyui", {})
    oll = raw.get("ollama", {})
    models = raw.get("models", {})
    cfg = Config(
        bind=srv.get("bind", "127.0.0.1"),
        port=int(srv.get("port", 8189)),
        allowed_hosts=list(srv.get("allowed_hosts", [])),
        data_dir=p(srv.get("data_dir", ""), "data"),
        gpu_name=srv.get("gpu_name", ""),
        comfyui_enabled=bool(comfy.get("enabled", True)),
        comfyui_url=comfy.get("url", "http://127.0.0.1:8188"),
        comfyui_container=comfy.get("container", "comfyui"),
        comfyui_link=comfy.get("link", ""),
        output_dir=p(comfy.get("output_dir", ""), "output"),
        lora_dir=p(comfy.get("lora_dir", ""), "loras"),
        output_subfolder=comfy.get("output_subfolder", "onegpu"),
        ollama_enabled=bool(oll.get("enabled", True)),
        ollama_service=oll.get("service", "ollama"),
        ollama_url=oll.get("url", "http://127.0.0.1:11434"),
        services=[Service(**s) for s in raw.get("services", [])],
        tts_service=raw.get("tts", {}).get("service", ""),
        image=models.get("image", {}),
        edit=models.get("edit", {}),
        video=models.get("video", {}),
        music=models.get("music", {}),
    )
    reserved = {"comfyui", "video", "ollama", "idle"}
    for s in cfg.services:
        if s.name in reserved:
            raise ValueError(f"service name '{s.name}' is reserved")
    return cfg
