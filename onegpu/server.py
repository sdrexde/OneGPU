"""OneGPU - one GPU, many AI workloads.

A single process that serves
  - a web dashboard (switch modes, generate images/videos/music, gallery),
  - a small JSON API (/api/*),
  - an MCP server (/mcp, streamable HTTP) so AI agents can use the GPU as tools.

Switching is manual and exclusive: exactly one workload owns the VRAM.
Everything except the dashboard page itself requires the shared token
(header X-OneGPU-Token / legacy X-GPU-Token, or ?token= for <img>/<video> tags).
"""

from __future__ import annotations

import asyncio
import base64
import threading
import time
import uuid
from pathlib import Path

import requests
import uvicorn
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image
from mcp.server.transport_security import TransportSecuritySettings

from . import config as config_mod
from . import workflows as wf
from .auth import Auth
from .gpu import GPU

CFG = config_mod.load()
AUTH = Auth(CFG.data_dir)
COMFY = wf.ComfyClient(CFG.comfyui_url)
VIDEO_JOBS: dict[str, dict] = {}


def _video_busy() -> bool:
    return any(j["state"] in ("queued", "running") for j in VIDEO_JOBS.values())


GPU_ = GPU(CFG, busy=_video_busy)
SUB = CFG.output_subfolder
DASHBOARD_FILE = Path(__file__).parent / "dashboard.html"

mcp = MCPServer("onegpu")


# ===========================================================================
# core logic (shared by MCP tools and REST routes)
# ===========================================================================
def status_() -> dict:
    st = GPU_.status()
    st["video_jobs_running"] = sum(1 for j in VIDEO_JOBS.values() if j["state"] in ("queued", "running"))
    return st


def _need_comfy() -> dict | None:
    if not CFG.comfyui_enabled:
        return {"error": "ComfyUI ist in dieser Installation deaktiviert."}
    if not GPU_.comfy_running():
        return {"error": f"ComfyUI laeuft nicht (aktueller Modus: {GPU_.status()['mode']}). "
                         "Erst switch_mode('comfyui') bzw. 'video' aufrufen."}
    return None


def list_loras_() -> list[str]:
    return sorted(f.name for f in CFG.lora_dir.glob("*.safetensors")) if CFG.lora_dir.is_dir() else []


def _check_lora(name: str) -> dict | None:
    if name and name not in list_loras_():
        return {"error": f"LoRA '{name}' nicht gefunden. Vorhanden: {list_loras_() or '(keine)'}"}
    return None


def do_generate(prompt, negative="", width=1024, height=1024, steps=8, cfg=1.0, seed=-1,
                lora_name="", lora_strength=1.0) -> dict:
    if err := _need_comfy() or _check_lora(lora_name):
        return err
    ref = COMFY.run(wf.text_to_image(CFG.image, prompt, negative, width, height, steps, cfg, seed,
                                     f"{SUB}/gen", lora_name, lora_strength))
    return {"path": COMFY.path(ref), "data": COMFY.fetch(ref)}


def do_edit(image: bytes, prompt, strength=0.6, steps=4, cfg=1.0, seed=-1, lora_name="", lora_strength=1.0,
            engine="flux2") -> dict:
    if err := _need_comfy() or _check_lora(lora_name):
        return err
    name = COMFY.upload(image, f"onegpu_edit_{uuid.uuid4().hex[:8]}.png")
    if engine == "flux2":
        w = wf.flux2_edit(CFG.edit, prompt, name, steps, cfg, seed, f"{SUB}/edit")
    else:
        w = wf.img2img(CFG.image, prompt, name, strength, steps, cfg, seed, f"{SUB}/edit", lora_name, lora_strength)
    ref = COMFY.run(w, timeout=300)
    return {"path": COMFY.path(ref), "data": COMFY.fetch(ref)}


def do_music(tags, seconds=60, bpm=100, seed=-1, keyscale="C major", steps=8) -> dict:
    if err := _need_comfy():
        return err
    if not CFG.features()["music"]:
        return {"error": "Musik ist in dieser Installation nicht aktiviert ([models.music] enabled = true)."}
    ref = COMFY.run(wf.music(CFG.music, tags, seconds, bpm, seed, keyscale, steps, f"{SUB}/music"),
                    timeout=600, kind="audio")
    return {"path": COMFY.path(ref), "data": COMFY.fetch(ref)}


def _video_worker(job_id: str, workflow: dict) -> None:
    job = VIDEO_JOBS[job_id]
    job.update(state="running", started=time.time())
    try:
        ref = COMFY.run(workflow, timeout=3600, kind="images")  # SaveVideo reports under "images"
        job.update(state="done", path=COMFY.path(ref))
    except Exception as e:  # noqa: BLE001 - message is shown to the user
        job.update(state="error", error=str(e)[:1500])
    job["finished"] = time.time()


def start_video(image: bytes, prompt: str, width=480, height=832, seconds=5.0, seed=-1) -> dict:
    if err := _need_comfy():
        return err
    if not CFG.features()["video"]:
        return {"error": "Video ist in dieser Installation nicht aktiviert ([models.video] enabled = true)."}
    if _video_busy():
        return {"error": "Es laeuft bereits eine Video-Erzeugung - bitte warten (video_status)."}
    width = max(256, min(1280, int(width) // 16 * 16))
    height = max(256, min(1280, int(height) // 16 * 16))
    length = int(max(1.0, min(8.0, float(seconds))) * 16) // 4 * 4 + 1  # Wan wants 4n+1 frames @16 fps
    name = COMFY.upload(image, f"onegpu_vid_{uuid.uuid4().hex[:8]}.png")
    job_id = uuid.uuid4().hex[:10]
    VIDEO_JOBS[job_id] = {"state": "queued", "prompt": prompt, "width": width, "height": height,
                          "frames": length, "created": time.time()}
    w = wf.wan_i2v(CFG.video, prompt, name, width, height, length, seed, f"{SUB}/vid")
    threading.Thread(target=_video_worker, args=(job_id, w), daemon=True).start()
    return {"job_id": job_id, "frames": length, "width": width, "height": height}


def video_job(job_id: str) -> dict:
    job = VIDEO_JOBS.get(job_id)
    if job is None:
        return {"error": f"Unbekannter Auftrag: {job_id}"}
    view = {k: v for k, v in job.items() if k in ("state", "path", "error", "prompt", "width", "height", "frames")}
    view["seconds_elapsed"] = round((job.get("finished") or time.time()) - (job.get("started") or job["created"]))
    return view


def resolve_output(rel: str) -> Path | None:
    out = CFG.output_dir.resolve()
    p = (out / rel).resolve()
    return p if out in p.parents and p.is_file() else None


def list_files(pattern: str, limit: int) -> list[dict]:
    if not CFG.output_dir.is_dir():
        return []
    files = sorted(CFG.output_dir.rglob(pattern), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
    return [{"filename": str(f.relative_to(CFG.output_dir)), "size_kb": round(f.stat().st_size / 1024, 1),
             "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime))} for f in files]


def _image_from(image_b64: str, output_filename: str) -> bytes | dict:
    if output_filename:
        p = resolve_output(output_filename)
        return p.read_bytes() if p else {"error": f"Datei nicht gefunden: {output_filename}"}
    if image_b64:
        try:
            return base64.b64decode(image_b64)
        except ValueError:
            return {"error": "image_b64 ist ungueltig"}
    return {"error": "Bild fehlt: image_b64 oder output_filename angeben."}


# ===========================================================================
# MCP tools
# ===========================================================================
_MODE_DOC = ", ".join(f"'{m}'" for m in CFG.modes)


@mcp.tool()
def status() -> dict:
    """GPU status: active mode, which services run/are ready, loaded Ollama models, VRAM usage."""
    return status_()


def switch_mode(mode: str) -> dict:
    try:
        return GPU_.switch(mode)
    except ValueError as e:
        return {"error": str(e)}


switch_mode.__doc__ = (
    f"Switch the GPU to another workload. Available modes: {_MODE_DOC}. Everything else is stopped "
    "first so the target gets the whole VRAM. 'comfyui' = images/edit/music, 'video' = ComfyUI for "
    "generate_video, 'ollama' = Ollama LLMs; other modes are configured llama-server/TTS services:\n"
    + "\n".join(f"- '{s.name}': {s.label} - {s.description} ({s.url})" for s in CFG.services))
mcp.tool()(switch_mode)


@mcp.tool()
def generate_image(prompt: str, negative_prompt: str = "", width: int = 1024, height: int = 1024, steps: int = 8,
                   cfg: float = 1.0, seed: int = -1, lora_name: str = "", lora_strength: float = 1.0):
    """Text-to-image with Z-Image Turbo via ComfyUI (defaults steps=8, cfg=1 suit the turbo model).
    lora_name: a file from list_loras() to keep a character consistent. Requires mode 'comfyui'."""
    res = do_generate(prompt, negative_prompt, width, height, steps, cfg, seed, lora_name, lora_strength)
    if "error" in res:
        return res["error"]
    return [f"Gespeichert als {res['path']}", Image(data=res["data"], format="png")]


@mcp.tool()
def edit_image(prompt: str, image_b64: str = "", output_filename: str = "", steps: int = 4, cfg: float = 1.0,
               seed: int = -1, engine: str = "flux2", strength: float = 0.6, lora_name: str = "",
               lora_strength: float = 1.0):
    """Edit an image by instruction. Source: image_b64 (PNG/JPEG) or output_filename of an earlier result.
    engine='flux2' (default): FLUX.2 Klein, describe the CHANGE ("make the jacket red"), the rest is kept.
    engine='img2img': Z-Image denoise (strength 0-1), follows the prompt weakly but supports LoRAs.
    Requires mode 'comfyui'."""
    raw = _image_from(image_b64, output_filename)
    if isinstance(raw, dict):
        return raw["error"]
    res = do_edit(raw, prompt, strength, steps, cfg, seed, lora_name, lora_strength, engine)
    if "error" in res:
        return res["error"]
    return [f"Gespeichert als {res['path']}", Image(data=res["data"], format="png")]


if CFG.features()["music"]:
    @mcp.tool()
    def generate_music(tags: str, seconds: float = 60, bpm: int = 100, seed: int = -1,
                       keyscale: str = "C major") -> dict:
        """Instrumental music (MP3) with ACE-Step 1.5 Turbo. tags: English style description
        (genre, instruments, mood). Saved as <subfolder>/music_*.mp3. Requires mode 'comfyui'."""
        res = do_music(tags, seconds, bpm, seed, keyscale)
        return res if "error" in res else {"path": res["path"], "size_kb": len(res["data"]) // 1024}


if CFG.features()["video"]:
    @mcp.tool()
    def generate_video(prompt: str, image_b64: str = "", output_filename: str = "", width: int = 480,
                       height: int = 832, seconds: float = 5.0, seed: int = -1) -> dict:
        """Start an image-to-video job with Wan 2.2 (14B). Start image: image_b64 OR output_filename
        of an earlier result (e.g. from list_outputs). prompt: English, describe the MOTION (camera +
        subject), not the picture. 480x832 = 9:16; seconds 1-8 at 16 fps. Takes several minutes:
        returns a job_id at once - poll video_status(job_id). Requires mode 'video' (or 'comfyui')."""
        raw = _image_from(image_b64, output_filename)
        return raw if isinstance(raw, dict) else start_video(raw, prompt, width, height, seconds, seed)

    @mcp.tool()
    def video_status(job_id: str = "") -> dict | list:
        """State of a video job (queued/running/done/error, path, seconds_elapsed). Without job_id: all jobs."""
        return video_job(job_id) if job_id else [{"job_id": k, **video_job(k)} for k in VIDEO_JOBS]


@mcp.tool()
def list_loras() -> list[str]:
    """LoRA files available for generate_image / edit_image (engine='img2img')."""
    return list_loras_()


@mcp.tool()
def list_outputs(limit: int = 10) -> list[dict]:
    """Most recent generated images (PNG) in the ComfyUI output folder."""
    return list_files("*.png", limit)


@mcp.tool()
def get_output_image(filename: str):
    """Return a generated image (relative path as given by list_outputs)."""
    p = resolve_output(filename)
    return Image(data=p.read_bytes(), format="png") if p else f"Datei nicht gefunden: {filename}"


@mcp.tool()
def delete_output(filename: str) -> str:
    """Delete a generated file (relative path as given by list_outputs)."""
    p = resolve_output(filename)
    if p is None:
        return f"Datei nicht gefunden: {filename}"
    p.unlink()
    return f"Geloescht: {filename}"


# ===========================================================================
# HTTP routes
# ===========================================================================
def _authed(request: Request) -> bool:
    supplied = (request.headers.get("x-onegpu-token") or request.headers.get("x-gpu-token")
                or request.query_params.get("token"))
    return AUTH.check_token(supplied)


def _deny() -> JSONResponse:
    return JSONResponse({"error": "unauthorized"}, status_code=401)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _result(res: dict, key: str) -> JSONResponse:
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return JSONResponse({"path": res["path"], key: _b64(res["data"])})


@mcp.custom_route("/", methods=["GET"])
async def dashboard(request: Request) -> HTMLResponse:
    return HTMLResponse(DASHBOARD_FILE.read_text())  # read per request: UI edits need no restart


@mcp.custom_route("/api/login", methods=["POST"])
async def api_login(request: Request) -> JSONResponse:
    b = await request.json()
    if not AUTH.verify(b.get("username", ""), b.get("password", "")):
        await asyncio.sleep(1)  # slow down guessing
        return JSONResponse({"error": "Benutzername oder Passwort falsch"}, status_code=401)
    return JSONResponse({"token": AUTH.token})


@mcp.custom_route("/api/change_password", methods=["POST"])
async def api_change_password(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    new = b.get("new_password", "")
    if len(new) < 8:
        return JSONResponse({"error": "Neues Passwort muss mind. 8 Zeichen haben"}, status_code=400)
    if not AUTH.verify(AUTH.username, b.get("old_password", "")):
        return JSONResponse({"error": "Altes Passwort falsch"}, status_code=401)
    AUTH.set_password(new)
    return JSONResponse({"ok": True})


@mcp.custom_route("/api/config", methods=["GET"])
async def api_config(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    modes = []
    if CFG.comfyui_enabled:
        modes.append({"id": "comfyui", "label": "ComfyUI", "description": "Bilder erzeugen & bearbeiten",
                      "icon": "image", "link": CFG.comfyui_link})
        if CFG.features()["video"]:
            modes.append({"id": "video", "label": "Video", "description": "Wan 2.2 - Bild zu Video (in ComfyUI)",
                          "icon": "video", "link": ""})
    if CFG.ollama_enabled:
        modes.append({"id": "ollama", "label": "Ollama", "description": "Sprachmodelle (LLM)", "icon": "brain",
                      "link": ""})
    for s in CFG.services:
        modes.append({"id": s.name, "label": s.label, "description": s.description,
                      "icon": "voice" if s.name == CFG.tts_service else "chip", "link": s.link,
                      "api": f"{s.url}/v1" if s.openai_api else s.url})
    return JSONResponse({"name": "OneGPU", "gpu_name": CFG.gpu_name, "modes": modes,
                         "features": CFG.features(), "tts_mode": CFG.tts_service})


@mcp.custom_route("/api/status", methods=["GET"])
async def api_status(request: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(status_)) if _authed(request) else _deny()


@mcp.custom_route("/api/switch", methods=["POST"])
async def api_switch(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    try:
        return JSONResponse(await asyncio.to_thread(GPU_.switch, b.get("mode", "")))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@mcp.custom_route("/api/outputs", methods=["GET"])
async def api_outputs(request: Request) -> JSONResponse:
    return JSONResponse(list_files("*.png", 60)) if _authed(request) else _deny()


@mcp.custom_route("/api/outputs/delete", methods=["POST"])
async def api_delete_output(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    p = resolve_output((await request.json()).get("filename", ""))
    if p is None:
        return JSONResponse({"error": "Datei nicht gefunden"}, status_code=404)
    p.unlink()
    return JSONResponse({"ok": True})


@mcp.custom_route("/api/loras", methods=["GET"])
async def api_loras(request: Request) -> JSONResponse:
    return JSONResponse(list_loras_()) if _authed(request) else _deny()


@mcp.custom_route("/api/generate", methods=["POST"])
async def api_generate(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    res = await asyncio.to_thread(
        do_generate, b.get("prompt", ""), b.get("negative_prompt", ""), int(b.get("width", 1024)),
        int(b.get("height", 1024)), int(b.get("steps", 8)), float(b.get("cfg", 1.0)), int(b.get("seed", -1)),
        b.get("lora_name", ""), float(b.get("lora_strength", 1.0)))
    return _result(res, "image_b64")


@mcp.custom_route("/api/edit", methods=["POST"])
async def api_edit(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    raw = _image_from(b.get("image_b64", ""), b.get("output_filename", ""))
    if isinstance(raw, dict):
        return JSONResponse(raw, status_code=400)
    engine = b.get("engine", "flux2")
    res = await asyncio.to_thread(
        do_edit, raw, b.get("prompt", ""), float(b.get("strength", 0.6)),
        int(b.get("steps", 4 if engine == "flux2" else 8)), float(b.get("cfg", 1.0)), int(b.get("seed", -1)),
        b.get("lora_name", ""), float(b.get("lora_strength", 1.0)), engine)
    return _result(res, "image_b64")


@mcp.custom_route("/api/music", methods=["POST"])
async def api_music(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    res = await asyncio.to_thread(do_music, b.get("tags", ""), float(b.get("seconds", 60)), int(b.get("bpm", 100)),
                                  int(b.get("seed", -1)), b.get("keyscale", "C major"), int(b.get("steps", 8)))
    return _result(res, "audio_b64")


@mcp.custom_route("/api/video", methods=["POST"])
async def api_video(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    b = await request.json()
    raw = _image_from(b.get("image_b64", ""), b.get("output_filename", ""))
    if isinstance(raw, dict):
        return JSONResponse(raw, status_code=400)
    res = await asyncio.to_thread(start_video, raw, b.get("prompt", ""), int(b.get("width", 480)),
                                  int(b.get("height", 832)), float(b.get("seconds", 5)), int(b.get("seed", -1)))
    return JSONResponse(res, status_code=400 if "error" in res else 200)


@mcp.custom_route("/api/video/{job_id}", methods=["GET"])
async def api_video_status(request: Request) -> JSONResponse:
    if not _authed(request):
        return _deny()
    res = video_job(request.path_params["job_id"])
    return JSONResponse(res, status_code=404 if "error" in res else 200)


@mcp.custom_route("/api/videos", methods=["GET"])
async def api_videos(request: Request) -> JSONResponse:
    return JSONResponse(list_files("*.mp4", 30)) if _authed(request) else _deny()


@mcp.custom_route("/api/tts/{path:path}", methods=["GET", "POST", "DELETE"])
async def api_tts_proxy(request: Request):
    """Forwards dashboard calls to the configured TTS service (token required)."""
    if not _authed(request):
        return _deny()
    svc = CFG.service_map.get(CFG.tts_service)
    if svc is None:
        return JSONResponse({"error": "Kein TTS-Dienst konfiguriert."}, status_code=404)
    if not GPU_.http_ok(svc.url + svc.health_path):
        return JSONResponse({"error": f"Der TTS-Dienst laeuft nicht - bitte auf '{svc.label}' umschalten."},
                            status_code=503)
    body = await request.body()
    url = f"{svc.url}/{request.path_params['path']}"

    def fwd():
        return requests.request(request.method, url, data=body or None, timeout=900,
                                headers={"Content-Type": "application/json"} if body else {})
    r = await asyncio.to_thread(fwd)
    ctype = r.headers.get("content-type", "application/json")
    if "json" in ctype and r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return JSONResponse({"error": str(detail)}, status_code=r.status_code)
    return Response(r.content, status_code=r.status_code, media_type=ctype)


@mcp.custom_route("/outputs/{path:path}", methods=["GET"])
async def outputs_file(request: Request):
    if not _authed(request):
        return _deny()
    p = resolve_output(request.path_params["path"])
    return FileResponse(p) if p else JSONResponse({"error": "not found"}, status_code=404)


class _MCPTokenMiddleware(BaseHTTPMiddleware):
    """Protects /mcp with the shared token (the /api/* routes check it themselves)."""

    async def dispatch(self, request: Request, call_next):
        if request.url.path.startswith("/mcp") and not _authed(request):
            return _deny()
        return await call_next(request)


def main() -> None:
    hosts = [f"{CFG.bind}:{CFG.port}", f"localhost:{CFG.port}", f"127.0.0.1:{CFG.port}", *CFG.allowed_hosts]
    security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts)
    app = mcp.streamable_http_app(host=CFG.bind, transport_security=security)
    app.add_middleware(_MCPTokenMiddleware)
    print(f"[onegpu] modes: {', '.join(CFG.modes)} - dashboard on http://{CFG.bind}:{CFG.port}/", flush=True)
    uvicorn.run(app, host=CFG.bind, port=CFG.port, log_level="info")


if __name__ == "__main__":
    main()
