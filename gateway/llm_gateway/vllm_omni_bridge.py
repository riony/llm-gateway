"""vLLM-Omni API translation layer.

vLLM-Omni (`vllm serve <model> --omni`) serves diffusion image/video models,
but via NON-standard endpoints (verified against vllm-omni examples):

  IMAGE:  POST /v1/chat/completions
          body: {messages:[{role:user,content:<prompt>}], extra_body:{height,width,
                 num_inference_steps, true_cfg_scale, seed}}
          image returned as choices[0].message.content[0].image_url.url
          (a "data:image/png;base64,..." URL)

  VIDEO:  POST /v1/videos            (multipart form: prompt,width,height,num_frames,fps,...)
          async -> {"id":..., "status":"queued"}
          GET  /v1/videos/{id}       -> status
          GET  /v1/videos/{id}/content -> the video bytes

This bridge maps the gateway's OpenAI-style /v1/images/generations and
/v1/video/generations requests to vLLM-Omni's format and back — analogous to
comfyui_bridge, but for the native vLLM-Omni backend.
"""
import base64
import json
import logging
import time

import httpx
from fastapi import HTTPException

log = logging.getLogger(__name__)

IMAGE_TIMEOUT = 300.0


def _seed() -> int:
    return int(time.time() * 1000) % (2**32)


async def vllm_omni_generate_image(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    model: str,
    size: str = "1024x1024",
    n: int = 1,
    response_format: str = "b64_json",
    steps: int | None = None,
    cfg_scale: float | None = None,
) -> dict:
    """Translate OpenAI images request -> vLLM-Omni chat/completions, return
    OpenAI images response {created, data:[{b64_json}]}."""
    try:
        w, h = (int(x) for x in size.split("x"))
    except Exception:
        w, h = 1024, 1024
    extra = {"height": h, "width": w, "seed": _seed()}
    if steps:
        extra["num_inference_steps"] = int(steps)
    if cfg_scale:
        extra["true_cfg_scale"] = float(cfg_scale)

    images = []
    for _ in range(max(1, int(n))):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "extra_body": extra,
        }
        r = await client.post(f"{base_url}/v1/chat/completions", json=body, timeout=IMAGE_TIMEOUT)
        if r.status_code != 200:
            log.error("vllm-omni image %d: %s", r.status_code, r.text[:400])
            raise HTTPException(502, f"vLLM-Omni returned {r.status_code}: {r.text[:200]}")
        d = r.json()
        url = _extract_image_url(d)
        if not url:
            raise HTTPException(502, f"no image in vLLM-Omni response: {json.dumps(d)[:200]}")
        b64 = url.split(",", 1)[1] if url.startswith("data:") else url
        if response_format == "b64_json":
            images.append({"b64_json": b64})
        else:
            images.append({"url": url if url.startswith("data:") else f"data:image/png;base64,{b64}"})
    log.info("vllm-omni: generated %d image(s) for %s", len(images), model)
    return {"created": int(time.time()), "data": images}


def _extract_image_url(d: dict):
    """Pull the base64 data URL out of a chat-completions response. Handles both
    the documented list-of-parts content and a plain-string fallback."""
    try:
        content = d["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return (part.get("image_url") or {}).get("url")
    elif isinstance(content, str) and content.startswith("data:"):
        return content
    return None


# What an omitted parameter means for a native video model. The route, the
# bridge and /v1/models capability metadata all read this one table (v0.3.57).
NATIVE_VIDEO_DEFAULTS = {"width": 832, "height": 480, "num_frames": 33}


def native_video_params(width=None, height=None, num_frames=None) -> dict:
    """The effective width/height/num_frames for a native video request."""
    d = NATIVE_VIDEO_DEFAULTS
    return {"width": d["width"] if width is None else width,
            "height": d["height"] if height is None else height,
            "num_frames": d["num_frames"] if num_frames is None else num_frames}


async def vllm_omni_submit_video(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    model: str,
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    steps: int | None = None,
    fps: int | None = None,
) -> str:
    """POST /v1/videos (multipart form). Returns the async job id."""
    eff = native_video_params(width, height, num_frames)
    width, height, num_frames = eff["width"], eff["height"], eff["num_frames"]
    data = {
        "prompt": prompt,
        "width": str(width),
        "height": str(height),
        "num_frames": str(num_frames),
    }
    if steps:
        data["num_inference_steps"] = str(steps)
    if fps:
        data["fps"] = str(fps)
    r = await client.post(f"{base_url}/v1/videos", data=data, timeout=120.0)
    if r.status_code not in (200, 202):
        log.error("vllm-omni video submit %d: %s", r.status_code, r.text[:400])
        raise HTTPException(502, f"vLLM-Omni video returned {r.status_code}: {r.text[:200]}")
    vid = r.json().get("id", "")
    if not vid:
        raise HTTPException(502, f"no video id in response: {r.text[:200]}")
    return vid


async def vllm_omni_poll_video(
    client: httpx.AsyncClient,
    base_url: str,
    video_id: str,
    response_format: str = "b64_json",
) -> dict:
    """Single-shot poll: check status, and if complete fetch the content bytes.
    Returns {"status":"processing"} until ready, else OpenAI-style data list."""
    # status
    try:
        sr = await client.get(f"{base_url}/v1/videos/{video_id}", timeout=30.0)
        if sr.status_code == 200:
            st = (sr.json() or {}).get("status", "")
            if st in ("queued", "processing", "in_progress", "running", "pending"):
                return {"status": "processing"}
            if st in ("failed", "error", "cancelled"):
                raise HTTPException(502, f"vLLM-Omni video job {st}")
    except HTTPException:
        raise
    except Exception:
        pass  # status endpoint optional; fall through to content probe
    # content
    cr = await client.get(f"{base_url}/v1/videos/{video_id}/content", timeout=120.0)
    if cr.status_code != 200:
        return {"status": "processing"}
    raw = cr.content
    b64 = base64.b64encode(raw).decode("ascii")
    log.info("vllm-omni: video %s complete (%d bytes)", video_id, len(raw))
    from .comfyui_bridge import sniff_media_type          # v0.3.56: type from the bytes
    mt = sniff_media_type(cr.content, "video.mp4")
    if response_format == "b64_json":
        return {"created": int(time.time()), "media_type": mt, "data": [{"b64_json": b64, "media_type": mt}]}
    return {"created": int(time.time()), "media_type": mt, "data": [{"url": f"data:{mt};base64,{b64}", "media_type": mt}]}
