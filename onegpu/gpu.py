"""GPU mode status and exclusive switching.

Only one workload owns the GPU at a time. Switching always stops every other
workload first (the whole Ollama service, not just the model - otherwise a
client pinging Ollama reloads the model and steals the VRAM again), then
starts the target and waits until it answers.
"""

from __future__ import annotations

import subprocess
import time
from typing import Callable

import requests

from .config import Config


def _run(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class GPU:
    def __init__(self, cfg: Config, busy: Callable[[], bool] = lambda: False):
        self.cfg = cfg
        self.busy = busy  # returns True while a long job (video) must not be interrupted
        self.video_flag = cfg.data_dir / "video_mode.flag"

    # ---- probes ----------------------------------------------------------
    @staticmethod
    def vram() -> tuple[int, int]:
        try:
            out = _run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
            used, total = out.stdout.strip().splitlines()[0].split(",")
            return int(used), int(total)
        except Exception:  # noqa: BLE001 - no NVIDIA tooling available
            return 0, 0

    def comfy_running(self) -> bool:
        if not self.cfg.comfyui_enabled:
            return False
        out = _run(["docker", "inspect", "-f", "{{.State.Running}}", self.cfg.comfyui_container])
        return out.returncode == 0 and out.stdout.strip() == "true"

    @staticmethod
    def unit_active(unit: str) -> bool:
        return _run(["systemctl", "is-active", unit]).stdout.strip() in ("active", "activating")

    @staticmethod
    def http_ok(url: str) -> bool:
        try:
            return requests.get(url, timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def ollama_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.cfg.ollama_url}/api/ps", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return []

    # ---- status ----------------------------------------------------------
    def status(self) -> dict:
        used, total = self.vram()
        comfy = self.comfy_running()
        ollama = self.cfg.ollama_enabled and self.unit_active(self.cfg.ollama_service)
        svc_on = {s.name: self.unit_active(s.service) for s in self.cfg.services}
        active_svc = next((n for n, on in svc_on.items() if on), None)
        mode = "comfyui" if comfy else (active_svc or ("ollama" if ollama else "idle"))
        if comfy and self.video_flag.exists():
            mode = "video"
        st = {"mode": mode, "comfyui_running": comfy, "ollama_service_active": ollama}
        for s in self.cfg.services:
            st[f"{s.name}_service_active"] = svc_on[s.name]
            st[f"{s.name}_ready"] = self.http_ok(s.url + s.health_path) if svc_on[s.name] else False
            st[f"{s.name}_url"] = f"{s.url}/v1" if s.openai_api else s.url
        st.update(ollama_loaded_models=self.ollama_models() if ollama else [],
                  vram_used_mb=used, vram_total_mb=total)
        return st

    # ---- switching -------------------------------------------------------
    def switch(self, mode: str) -> dict:
        if mode not in self.cfg.modes:
            raise ValueError("mode must be one of: " + ", ".join(self.cfg.modes))
        if mode not in ("comfyui", "video") and self.busy():
            raise ValueError("A video job is still running - wait until it has finished.")

        if mode == "video":
            self.video_flag.touch()
        else:
            self.video_flag.unlink(missing_ok=True)
        target = "comfyui" if mode == "video" else mode

        for s in self.cfg.services:
            if s.name != target and self.unit_active(s.service):
                _run(["systemctl", "stop", s.service], timeout=90)
        if target != "comfyui" and self.comfy_running():
            _run(["docker", "stop", self.cfg.comfyui_container], timeout=60)
        if target != "ollama" and self.cfg.ollama_enabled and self.unit_active(self.cfg.ollama_service):
            _run(["systemctl", "stop", self.cfg.ollama_service], timeout=60)

        if target == "ollama":
            _run(["systemctl", "start", self.cfg.ollama_service])
        elif target == "comfyui":
            if not self.comfy_running():
                _run(["docker", "start", self.cfg.comfyui_container])
            self._wait(lambda: self.http_ok(f"{self.cfg.comfyui_url}/system_stats"), 60)
        else:
            s = self.cfg.service_map[target]
            if not self.unit_active(s.service):
                _run(["systemctl", "start", s.service])
            self._wait(lambda: self.http_ok(s.url + s.health_path) or not self.unit_active(s.service),
                       s.startup_timeout)
        return self.status()

    @staticmethod
    def _wait(cond: Callable[[], bool], seconds: int) -> None:
        for _ in range(seconds):
            if cond():
                return
            time.sleep(1)
