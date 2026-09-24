"""ComfyUI API translation layer.

Translates OpenAI-compatible /v1/images/generations requests into
ComfyUI workflow JSON, submits them asynchronously, polls for completion,
and returns results in OpenAI format.

ComfyUI API:
  POST /prompt          — submit workflow JSON, returns {prompt_id, number}
  GET  /history/{id}    — check status, get output filenames
  GET  /view?filename=  — retrieve generated image/video bytes
  GET  /system_stats    — health check
  GET  /queue           — queue status (running/pending counts)
"""
import base64
import httpx
import json
import logging
import time
from fastapi import HTTPException

log = logging.getLogger(__name__)

# Timeout for polling ComfyUI results (image gen: 5 min, video gen: 20 min)
IMAGE_POLL_TIMEOUT = 300
VIDEO_POLL_TIMEOUT = 1200


def _build_sdxl_workflow(prompt: str, size: str, n: int = 1,
                         steps: int = 30, cfg: float = 7.5) -> dict:
    """Build a ComfyUI workflow JSON for SDXL Base 1.0 text-to-image.

    SDXL uses 30 steps with CFG 7.5 by default. The checkpoint file
    sd_xl_base_1.0.safetensors is loaded from the models/checkpoints dir.
    """
    w, h = (int(x) for x in size.split("x"))
    workflow = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(time.time()) % (2**32),
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            }
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": n},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "", "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": "sdxl_gateway"},
        },
    }
    return workflow


def _build_flux_workflow(prompt: str, size: str, n: int = 1,
                         steps: int = 4) -> dict:
    """Build a ComfyUI workflow JSON for Flux.1-schnell text-to-image.

    Flux-schnell uses 4 steps by default. The workflow loads the model
    from the checkpoints folder, encodes the prompt, and generates.
    """
    w, h = (int(x) for x in size.split("x"))
    workflow = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(time.time()) % (2**32),
                "steps": steps,
                "cfg": 0.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["10", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            }
        },
        "4": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "flux1-schnell.safetensors",
                "weight_dtype": "fp8_e4m3fn",
            }
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": n},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["11", 0]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "", "clip": ["11", 0]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["9", 0]},
        },
        "9": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "ae.safetensors"},
        },
        "10": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["4", 0],
                "image_shape": 0,
                "shift": 1.73,
                "terminal_time": 1.0,
            },
        },
        "11": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": "t5xxl_fp8_e4m3fn.safetensors",
                "clip_name2": "clip_l.safetensors",
                "type": "flux",
            },
        },
        "12": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": "flux_gateway"},
        },
    }
    return workflow


def _seed() -> int:
    return int(time.time() * 1000) % (2**32)


def _build_qwen_image_workflow(prompt: str, size: str, n: int = 1,
                               steps: int = 20, cfg: float = 2.5) -> dict:
    """Qwen-Image (20B MMDiT). UNETLoader + CLIPLoader(type=qwen_image) +
    EmptySD3LatentImage + ModelSamplingAuraFlow. Node names verified against
    the live ComfyUI /object_info."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "8": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "qwen_gateway"}},
    }


def _build_qwen_image21_workflow(prompt: str, size: str, n: int = 1,
                                 steps: int = 25, cfg: float = 1.0) -> dict:
    """Qwen-Image-2.1. TextEncodeQwenImage21 (positive+negative from ONE node,
    output slots 0/1) feeds KSampler directly; plain EmptyLatentImage.
    Verified against the official ComfyUI workflow template and a live
    smoke run (ComfyUI 0.37.0, PR #16400)."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["2", 0], "prompt": prompt, "negative_prompt": "", "resolution": max(w, h)}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "6": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0]}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "qwen21_gateway"}},
    }


def _build_zimage_workflow(prompt: str, size: str, n: int = 1,
                           steps: int = 8, cfg: float = 1.0) -> dict:
    """Z-Image-Turbo (6B, Apache 2.0). UNETLoader + CLIPLoader(type=lumina2,
    qwen_3_4b encoder) + EmptySD3LatentImage + ModelSamplingAuraFlow(3.0);
    8-step turbo (cfg 1, res_multistep). Verified live (ComfyUI 0.37.0)."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "zimage_gateway"}},
    }


def _build_hidream_o1_workflow(prompt: str, size: str, n: int = 1,
                               steps: int = 40, cfg: float = 5.0) -> dict:
    """HiDream-O1-Image (8B, MIT) text-to-image. CheckpointLoaderSimple +
    ModelNoiseScale(8) + BasicScheduler(normal) + SamplerCustom. Pixel-space
    DiT: EmptyHiDreamO1LatentImage, VAE from the checkpoint (output 2).
    Values match the official ComfyUI template; verified live (0.37.0)."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "hidream_o1_image_bf16.safetensors"}},
        "2": {"class_type": "ModelNoiseScale", "inputs": {"model": ["1", 0], "noise_scale": 8}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": ""}},
        "5": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "normal", "steps": steps, "denoise": 1.0}},
        "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "dpmpp_2m_sde_gpu"}},
        "7": {"class_type": "EmptyHiDreamO1LatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "SamplerCustom", "inputs": {"model": ["2", 0], "add_noise": True, "noise_seed": _seed(), "cfg": cfg, "positive": ["3", 0], "negative": ["4", 0], "sampler": ["6", 0], "sigmas": ["5", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "hidream_o1_gateway"}},
    }


def _build_flux2_workflow(prompt: str, size: str, n: int = 1,
                          steps: int = 20, guidance: float = 4.0) -> dict:
    """FLUX.2 [dev] (32B). UNETLoader + CLIPLoader(type=flux2, Mistral-3 encoder)
    + EmptyFlux2LatentImage + FluxGuidance; guidance-distilled so cfg=1 with a
    zeroed negative."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2_dev_fp8mixed.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "mistral_3_small_flux2_fp8.safetensors", "type": "flux2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": guidance}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "flux2_gateway"}},
    }


def _build_hidream_i1_workflow(prompt: str, size: str, n: int = 1,
                               steps: int = 16, cfg: float = 1.0) -> dict:
    """HiDream-I1 (17B, MIT) text-to-image — the Fast distilled variant
    (16 steps, cfg 1, lcm). Four text encoders (clip_l, clip_g, t5xxl, llama)
    via QuadrupleCLIPLoader + CLIPTextEncodeHiDream + EmptySD3LatentImage +
    ModelSamplingSD3. (HiDream-O1 is a reasoning/edit model whose transformer
    needs input_ids/position_ids conditioning ComfyUI has no T2I node for, so
    the deployable HiDream image model is I1.) Node names verified via
    /object_info."""
    w, h = (int(x) for x in size.split("x"))
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "hidream_i1_fast_fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "QuadrupleCLIPLoader", "inputs": {"clip_name1": "clip_l_hidream.safetensors", "clip_name2": "clip_g_hidream.safetensors", "clip_name3": "t5xxl_fp8_e4m3fn_scaled.safetensors", "clip_name4": "llama_3.1_8b_instruct_fp8_scaled.safetensors"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncodeHiDream", "inputs": {"clip": ["2", 0], "clip_l": prompt, "clip_g": prompt, "t5xxl": prompt, "llama": prompt}},
        "5": {"class_type": "CLIPTextEncodeHiDream", "inputs": {"clip": ["2", 0], "clip_l": "", "clip_g": "", "t5xxl": "", "llama": ""}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "8": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "lcm", "scheduler": "normal", "denoise": 1.0, "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "hidream_gateway"}},
    }


def _image_workflow_for(model: str, prompt: str, size: str, n: int) -> dict:
    """Select and build the image workflow for a served model name.

    Order matters: more specific matches first (qwen 2.1 before qwen,
    hidream-o1 before hidream, z-image before the flux fallbacks)."""
    model_lower = model.lower()
    if "qwen" in model_lower and ("2.1" in model_lower or "2_1" in model_lower):
        return _build_qwen_image21_workflow(prompt, size, n)
    if "qwen" in model_lower:
        return _build_qwen_image_workflow(prompt, size, n)
    if "hidream" in model_lower and ("o1" in model_lower or "-o-1" in model_lower):
        return _build_hidream_o1_workflow(prompt, size, n)
    if "hidream" in model_lower:
        return _build_hidream_i1_workflow(prompt, size, n)
    if "z-image" in model_lower or "z_image" in model_lower or "zimage" in model_lower:
        return _build_zimage_workflow(prompt, size, n)
    if "flux2" in model_lower or "flux-2" in model_lower or "flux.2" in model_lower:
        return _build_flux2_workflow(prompt, size, n)
    if "sdxl" in model_lower or "stable-diffusion" in model_lower:
        return _build_sdxl_workflow(prompt, size, n)
    if "flux" in model_lower:
        return _build_flux_workflow(prompt, size, n)
    # Default to SDXL workflow (most broadly compatible)
    return _build_sdxl_workflow(prompt, size, n)


async def comfyui_generate(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    model: str,
    size: str = "1024x1024",
    n: int = 1,
    response_format: str = "b64_json",
) -> dict:
    """Submit an image generation request to ComfyUI and return OpenAI-format response.

    Args:
        client: httpx.AsyncClient for making requests
        base_url: ComfyUI server URL (e.g. http://192.168.x.x:31888)
        prompt: text prompt
        model: model name (used for response metadata)
        size: image size (WxH)
        n: number of images
        response_format: "b64_json" or "url"

    Returns:
        OpenAI-compatible response dict: {"created": ts, "data": [{"b64_json": ...}]}
    """
    # Build workflow based on model
    workflow = _image_workflow_for(model, prompt, size, n)

    # Submit to ComfyUI
    resp = await client.post(
        f"{base_url}/prompt",
        json={"prompt": workflow},
        headers={"Content-Type": "application/json"},
        timeout=30.0,
    )
    if resp.status_code != 200:
        log.error("comfyui: POST /prompt returned %d: %s", resp.status_code, resp.text[:500])
        raise HTTPException(status_code=502, detail=f"ComfyUI returned {resp.status_code}: {resp.text[:200]}")
    result = resp.json()
    prompt_id = result["prompt_id"]
    log.info("comfyui: submitted prompt_id=%s for model=%s", prompt_id, model)

    # Poll for completion
    deadline = time.time() + IMAGE_POLL_TIMEOUT
    while time.time() < deadline:
        await _sleep(2)
        hist_resp = await client.get(
            f"{base_url}/history/{prompt_id}",
            timeout=10.0,
        )
        if hist_resp.status_code != 200:
            continue
        history = hist_resp.json()
        if prompt_id not in history:
            continue

        prompt_data = history[prompt_id]
        # Check for errors
        status = prompt_data.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI job failed: {status.get('messages', 'unknown error')}")

        # Extract output images
        images = []
        outputs = prompt_data.get("outputs", {})
        for node_id, node_output in outputs.items():
            for img_info in node_output.get("images", []):
                filename = img_info["filename"]
                subfolder = img_info.get("subfolder", "")
                img_type = img_info.get("type", "output")

                # Fetch the image bytes
                params = {"filename": filename, "subfolder": subfolder, "type": img_type}
                img_resp = await client.get(
                    f"{base_url}/view",
                    params=params,
                    timeout=30.0,
                )
                img_resp.raise_for_status()

                if response_format == "b64_json":
                    b64 = base64.b64encode(img_resp.content).decode("ascii")
                    images.append({"b64_json": b64})
                else:
                    # Return as a data URL (the gateway can't serve files directly)
                    b64 = base64.b64encode(img_resp.content).decode("ascii")
                    images.append({"url": f"data:image/png;base64,{b64}"})

        if images:
            log.info("comfyui: prompt_id=%s completed with %d image(s)", prompt_id, len(images))
            return {
                "created": int(time.time()),
                "data": images,
            }

    raise TimeoutError(f"ComfyUI job {prompt_id} timed out after {IMAGE_POLL_TIMEOUT}s")


# ============================ Video Generation ============================

def _build_ltx23_t2v_workflow(prompt: str, width: int = 768, height: int = 512,
                              num_frames: int = 97, steps: int = 8,
                              seed: int = None) -> dict:
    """LTX-2.3 (22B) audio+video text-to-video. Dev-fp8 checkpoint +
    distilled-1.1 LoRA (0.5), gemma-3-12B encoder via LTXAVTextEncoderLoader,
    AV latent concat, ManualSigmas distilled schedule, SamplerCustomAdvanced.
    Saves H.264 MP4 with an AAC audio track (SaveVideo format=auto).
    Verified live (ComfyUI 0.37.0): 768x512, 97 frames @ 25fps -> 3.88s mp4."""
    if seed is None:
        seed = int(time.time()) % (2**32)
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ltx-2.3-22b-dev-fp8.safetensors"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors", "strength_model": 0.5}},
        "3": {"class_type": "LTXAVTextEncoderLoader", "inputs": {"text_encoder": "gemma_3_12B_it_fp4_mixed.safetensors", "ckpt_name": "ltx-2.3-22b-dev-fp8.safetensors", "device": "default"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "worst quality, blurry, jittery, distorted"}},
        "6": {"class_type": "LTXVConditioning", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "frame_rate": 25.0}},
        "7": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": num_frames, "batch_size": 1}},
        "8": {"class_type": "LTXVAudioVAELoader", "inputs": {"ckpt_name": "ltx-2.3-22b-dev-fp8.safetensors"}},
        "9": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": num_frames, "frame_rate": 25.0, "batch_size": 1, "audio_vae": ["8", 0]}},
        "10": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["7", 0], "audio_latent": ["9", 0]}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"}},
        "14": {"class_type": "CFGGuider", "inputs": {"model": ["2", 0], "positive": ["6", 0], "negative": ["6", 1], "cfg": 1.0}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0], "sigmas": ["13", 0], "latent_image": ["10", 0]}},
        "16": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["15", 0]}},
        "17": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["16", 0], "vae": ["1", 2], "tile_size": 768, "overlap": 64, "temporal_size": 4096, "temporal_overlap": 4}},
        "18": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["16", 1], "audio_vae": ["8", 0]}},
        "19": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": 25.0, "audio": ["18", 0]}},
        "20": {"class_type": "SaveVideo", "inputs": {"video": ["19", 0], "filename_prefix": "ltx23_gateway", "format": "auto"}},
    }


def _build_ltx_video_workflow(prompt: str, width: int = 768, height: int = 512,
                              num_frames: int = 97, steps: int = 30,
                              seed: int = None) -> dict:
    """Build a ComfyUI workflow JSON for LTX-Video text-to-video.

    LTX-Video checkpoint contains model+VAE but NOT a text encoder.
    We load the checkpoint for model+VAE, then load the T5 text encoder
    separately via CLIPLoader with type="ltxv".

    Model files needed:
    - checkpoints/ltx-video-2b-v0.9.5.safetensors (model+VAE)
    - text_encoders/umt5_xxl.safetensors (T5 text encoder, downloaded separately)
    """
    if seed is None:
        seed = int(time.time()) % (2**32)

    # Try to find the T5 encoder file — it may have different names
    # depending on which download succeeded
    t5_file = "umt5_xxl_fp8_e4m3fn.safetensors"  # from Comfy-Org

    workflow = {
        # Load model + VAE from checkpoint
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "ltx-video-2b-v0.9.5.safetensors"},
        },
        # Load T5 text encoder separately (checkpoint doesn't include CLIP)
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": t5_file, "type": "ltxv"},
        },
        # Encode positive prompt
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        # Encode negative prompt
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "static, blurry, low quality, watermark", "clip": ["2", 0]},
        },
        # Create empty video latent
        "5": {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {
                "width": width,
                "height": height,
                "length": num_frames,
                "batch_size": 1,
            },
        },
        # Sample
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": 3.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
            },
        },
        # Decode to frames
        "7": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        },
        # Save as animated WebP
        "8": {
            "class_type": "SaveAnimatedWEBP",
            "inputs": {
                "images": ["7", 0],
                "filename_prefix": "ltx_video_gateway",
                "fps": 8.0,
                "lossless": False,
                "quality": 80,
                "method": "default",
            },
        },
    }
    return workflow


def _build_wan22_t2v_workflow(prompt: str, width: int = 1280, height: int = 704,
                              num_frames: int = 121, steps: int = 30,
                              cfg: float = 5.0) -> dict:
    """Wan 2.2 TI2V-5B text-to-video. UNETLoader + CLIPLoader(type=wan) +
    Wan22ImageToVideoLatent (empty, no start_image) + ModelSamplingSD3.
    Node names verified against the live ComfyUI /object_info. The 5B model's
    native resolution is 1280x704 @ 24fps."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "static, blurry, low quality, watermark, distorted", "clip": ["2", 0]}},
        "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": width, "height": height, "length": num_frames, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "8": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["9", 0], "filename_prefix": "wan_gateway", "fps": 24.0, "lossless": False, "quality": 85, "method": "default"}},
    }


async def _upload_image_to_comfyui(
    client: httpx.AsyncClient,
    base_url: str,
    image_bytes: bytes,
    filename: str = "input_image.png",
) -> str:
    """Upload an image to ComfyUI's /upload/image endpoint and return the filename
    assigned by the server (may differ from the requested filename)."""
    import io
    files = {"image": (filename, io.BytesIO(image_bytes), "image/png")}
    resp = await client.post(
        f"{base_url}/upload/image",
        files=files,
        data={"overwrite": "true"},
        timeout=30.0,
    )
    resp.raise_for_status()
    result = resp.json()
    return result.get("name", filename)


def _build_ltx_i2v_workflow(
    prompt: str,
    image_filename: str,
    width: int = 768,
    height: int = 512,
    num_frames: int = 25,
    steps: int = 20,
    seed: int = None,
) -> dict:
    """LTX-Video image-to-video. Loads the first frame from an uploaded image,
    then generates subsequent frames conditioned on it."""
    if seed is None:
        seed = int(time.time()) % (2**32)

    t5_file = "umt5_xxl_fp8_e4m3fn.safetensors"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ltx-video-2b-v0.9.5.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": t5_file, "type": "ltxv"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "static, blurry, low quality, watermark", "clip": ["2", 0]}},
        # Load the uploaded start image
        "10": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        # Resize to target dimensions for the video
        "11": {"class_type": "ImageResize", "inputs": {"image": ["10", 0], "width": width, "height": height, "interpolation": "lanczos", "method": "stretch"}},
        # VAE encode the image into latent space (first frame)
        "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": ["1", 2]}},
        # Create video latent with the encoded first frame
        "13": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": num_frames, "batch_size": 1}},
        # Blend: use the VAE-encoded image as the starting latent
        "14": {"class_type": "LTXVAddNoiseToFirstFrame", "inputs": {"sigmas": ["15", 0], "latent_image": ["13", 0], "image": ["12", 0]}},
        "15": {"class_type": "LTXVScheduler", "inputs": {"steps": steps, "max_shift": 0.6, "terminal": 0.3, "return_raw": False}},
        "6": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": steps, "cfg": 3.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["14", 0]}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["7", 0], "filename_prefix": "ltx_i2v_gateway", "fps": 8.0, "lossless": False, "quality": 80, "method": "default"}},
    }


def _build_wan22_i2v_workflow(
    prompt: str,
    image_filename: str,
    width: int = 1280,
    height: int = 704,
    num_frames: int = 121,
    steps: int = 30,
    cfg: float = 5.0,
) -> dict:
    """Wan 2.2 TI2V-5B image-to-video. Uses Wan22ImageToVideoLatent with a
    start_image (VAE-encoded) to condition generation on the input frame."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "static, blurry, low quality, watermark, distorted", "clip": ["2", 0]}},
        # Load and encode the start image
        "10": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        # I2V latent with start_image (the key difference from T2V)
        "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": width, "height": height, "length": num_frames, "batch_size": 1, "start_image": ["10", 0]}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "8": {"class_type": "KSampler", "inputs": {"seed": _seed(), "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10_save": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["9", 0], "filename_prefix": "wan_i2v_gateway", "fps": 24.0, "lossless": False, "quality": 85, "method": "default"}},
    }


async def comfyui_submit_video(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    model: str,
    width: int = 768,
    height: int = 512,
    num_frames: int = 97,
    steps: int = 30,
    image_b64: str = None,
) -> str:
    """Submit a video generation job to ComfyUI. Returns prompt_id for polling.

    If image_b64 is provided, uses image-to-video (I2V) workflow; otherwise
    uses text-to-video (T2V).
    """
    is_wan = "wan" in model.lower()
    is_ltx23 = "ltx-2.3" in model.lower() or "ltx2.3" in model.lower() or "ltx_2_3" in model.lower() or "ltx23" in model.lower()

    if image_b64:
        # Upload image to ComfyUI, then build I2V workflow
        image_bytes = base64.b64decode(image_b64)
        image_filename = await _upload_image_to_comfyui(client, base_url, image_bytes)
        log.info("comfyui: uploaded I2V start image as %s", image_filename)

        if is_wan:
            if (width, height) == (768, 512):
                width, height = 1280, 704
            workflow = _build_wan22_i2v_workflow(prompt, image_filename, width, height, num_frames, steps)
        else:
            workflow = _build_ltx_i2v_workflow(prompt, image_filename, width, height, num_frames, steps)
    else:
        if is_ltx23:
            workflow = _build_ltx23_t2v_workflow(prompt, width, height, num_frames, steps)
        elif is_wan:
            if (width, height) == (768, 512):
                width, height = 1280, 704
            workflow = _build_wan22_t2v_workflow(prompt, width, height, num_frames, steps)
        else:
            workflow = _build_ltx_video_workflow(prompt, width, height, num_frames, steps)

    resp = await client.post(
        f"{base_url}/prompt",
        json={"prompt": workflow},
        headers={"Content-Type": "application/json"},
        timeout=30.0,
    )
    if resp.status_code != 200:
        log.error("comfyui: video POST /prompt returned %d: %s", resp.status_code, resp.text[:500])
        raise HTTPException(status_code=502, detail=f"ComfyUI returned {resp.status_code}: {resp.text[:200]}")
    result = resp.json()
    prompt_id = result["prompt_id"]
    log.info("comfyui: submitted video prompt_id=%s for model=%s", prompt_id, model)
    return prompt_id


async def comfyui_poll_video(
    client: httpx.AsyncClient,
    base_url: str,
    prompt_id: str,
    response_format: str = "b64_json",
    max_wait: float = 0.0,
) -> dict:
    """Poll ComfyUI for video generation completion. Returns OpenAI-style response.

    Checks the history once immediately, then keeps polling only while within
    ``max_wait`` seconds. The default of 0 makes this a single-shot status
    check (returns/raises promptly) — appropriate for a GET poll endpoint that
    must not hold the connection open. Raises TimeoutError if not yet complete.
    """
    deadline = time.time() + max_wait
    while True:
        result = await _check_video_once(client, base_url, prompt_id, response_format)
        if result is not None:
            return result
        # Not ready yet — retry only while inside the wait budget.
        if time.time() >= deadline:
            break
        await _sleep(3)

    raise TimeoutError(f"ComfyUI video job {prompt_id} not complete within {max_wait:.0f}s")


async def _check_video_once(
    client: httpx.AsyncClient,
    base_url: str,
    prompt_id: str,
    response_format: str,
) -> "dict | None":
    """One history check. Returns an OpenAI-style response when the job has
    produced output, None if it's not ready yet, raises RuntimeError on error."""
    hist_resp = await client.get(f"{base_url}/history/{prompt_id}", timeout=10.0)
    if hist_resp.status_code != 200:
        return None
    history = hist_resp.json()
    if prompt_id not in history:
        return None

    prompt_data = history[prompt_id]
    status = prompt_data.get("status", {})
    if status.get("status_str") == "error":
        raise RuntimeError(f"ComfyUI video job failed: {status.get('messages', 'unknown error')}")

    outputs = prompt_data.get("outputs", {})
    for node_id, node_output in outputs.items():
        # Combined video output (gifs or mp4s)
        videos = node_output.get("gifs", []) + node_output.get("videos", [])
        if videos:
            results = []
            for v_info in videos:
                params = {"filename": v_info["filename"],
                          "subfolder": v_info.get("subfolder", ""),
                          "type": v_info.get("type", "output")}
                v_resp = await client.get(f"{base_url}/view", params=params, timeout=60.0)
                v_resp.raise_for_status()
                b64 = base64.b64encode(v_resp.content).decode("ascii")
                fmt = v_info.get("format", "video/mp4")
                if response_format == "b64_json":
                    results.append({"b64_json": b64})
                else:
                    results.append({"url": f"data:{fmt};base64,{b64}"})
            if results:
                log.info("comfyui: video prompt_id=%s completed", prompt_id)
                return {"created": int(time.time()), "data": results}

        # Frame-sequence / animated-webp output lands under "images"
        images = node_output.get("images", [])
        if images:
            results = []
            for img_info in images:
                params = {"filename": img_info["filename"],
                          "subfolder": img_info.get("subfolder", ""),
                          "type": img_info.get("type", "output")}
                img_resp = await client.get(f"{base_url}/view", params=params, timeout=30.0)
                img_resp.raise_for_status()
                b64 = base64.b64encode(img_resp.content).decode("ascii")
                results.append({"b64_json": b64})
            if results:
                log.info("comfyui: video prompt_id=%s completed (image frames)", prompt_id)
                return {"created": int(time.time()), "data": results}

    return None


async def _sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)
