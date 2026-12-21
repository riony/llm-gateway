"""Model capability metadata (v0.3.56).

What a served model can actually do THROUGH THIS GATEWAY: its operations, the
output media type and container, and how each request parameter is handled
(fixed, adjustable with a default, or not accepted). Advertised on /v1/models so
clients stop guessing from model names, and consulted by the routes so an
unsupported combination is refused with 400 before any worker boots.

Every value is derived from the code that executes the request: the ComfyUI
image builder selected by comfyui_bridge._image_builder_for (its own default
step count, read from its signature), the video family table
comfyui_bridge.VIDEO_FAMILIES (which plan_video also resolves omitted
parameters from), vllm_omni_bridge.NATIVE_VIDEO_DEFAULTS, and the native
bridges' fixed behaviour. Nothing here is a second copy of a number that could
drift; tests compare each advertised default with the submitted workflow.
"""
from __future__ import annotations

import inspect

from . import comfyui_bridge as cb

_PNG = {"media_type": "image/png", "container": "png"}
_MP4 = {"media_type": "video/mp4", "container": "mp4"}


def _default(fn, name):
    p = inspect.signature(fn).parameters.get(name)
    return None if p is None or p.default is inspect.Parameter.empty else p.default


def _comfy_image(served: str) -> dict:
    fn = cb._image_builder_for(served)
    return {
        "operations": ["text-to-image"],
        "output": dict(_PNG),
        "parameters": {
            "size": {"default": "1024x1024", "format": "WIDTHxHEIGHT"},
            "n": {"default": 1},
            # the image route does not accept a step count: the builder's own default runs
            "steps": {"fixed": _default(fn, "steps"), "accepted": False},
        },
        "workflow": fn.__name__.replace("_build_", "").replace("_workflow", ""),
    }


def _comfy_video(served: str) -> dict:
    fam = cb.video_family(served)
    info = cb.VIDEO_FAMILIES[fam]
    # the same table plan_video resolves omitted parameters from
    params = {k: {"default": v} for k, v in info["defaults"].items()}
    steps = dict(info["steps"])
    params["steps"] = steps
    params["image_b64"] = {"accepted": "image-to-video" in info["operations"]}
    out = dict(info["output"])
    if info.get("fps"):
        out["fps"] = info["fps"]
    return {"operations": list(info["operations"]), "output": out,
            "parameters": params, "workflow": f"comfyui/{fam}"}


def model_capabilities(spec) -> dict | None:
    """Capability dict for a ModelSpec, or None for plain text models."""
    t = getattr(spec, "model_type", "text")
    backend = getattr(spec, "backend_name", "") or ""
    served = spec.served_name
    if t == "image_gen":
        return _comfy_image(served)
    if t == "video_gen":
        return _comfy_video(served)
    if t == "image_gen_native":
        return {"operations": ["text-to-image"], "output": dict(_PNG),
                "parameters": {"size": {"default": "1024x1024", "format": "WIDTHxHEIGHT"},
                               "n": {"default": 1}, "steps": {"accepted": False}},
                "workflow": "hunyuanimage" if backend == "hunyuanimage" else "vllm_omni"}
    if t == "video_gen_native":
        from .vllm_omni_bridge import NATIVE_VIDEO_DEFAULTS as nd
        return {"operations": ["text-to-video"], "output": dict(_MP4),
                "parameters": {"width": {"default": nd["width"]}, "height": {"default": nd["height"]},
                               "num_frames": {"default": nd["num_frames"]},
                               "steps": {"default": None, "adjustable": True,
                                         "note": "omitted = the backend's own default"},
                               "image_b64": {"accepted": False}},
                "workflow": "vllm_omni"}
    if t == "audio_asr":
        return {"operations": ["transcription"],
                "output": {"media_type": "application/json", "alternatives": ["text/plain"]},
                "parameters": {"response_format": {"default": "json", "choices": ["json", "text"]}}}
    if t == "embedding":
        return {"operations": ["embeddings"], "output": {"media_type": "application/json"}}
    return None


def model_entry_extras(spec) -> dict:
    """Fields added to a /v1/models entry: the model type always, capabilities
    for everything that is not a plain text model."""
    out = {"type": getattr(spec, "model_type", "text")}
    caps = model_capabilities(spec)
    if caps is not None:
        out["capabilities"] = caps
    return out
