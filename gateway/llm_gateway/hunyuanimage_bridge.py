"""HunyuanImage-3.0 API translation layer.

HunyuanImage-3.0 is served by Tencent's custom vLLM fork
(kippergong/vllm feature/hunyuan_image_3.0). It is NOT a diffusion model — it's
an autoregressive+diffusion (Transfusion) causal LM that emits image tokens, and
its serving API is a CUSTOM shape (verified against the repo's
vllm_infer/openai_client.py), distinct from the vLLM-Omni image path:

  POST /v1/chat/completions
    body: {
      model, messages:[{role:system,content:""},{role:user,content:<prompt>}],
      max_completion_tokens: 1, temperature: 0, seed: <int>,
      chat_template: <the pretrain "image" template with <|startoftext|>>,
      task_type: "hunyuan_image3",
      task_extra_kwargs: {diff_infer_steps, use_system_prompt, bot_task:"image",
                          image_size:"<height>x<width>"},
    }
    response: {"image": "data:image/png;base64,..." | "<base64>"}   (TOP-LEVEL key)

This is why HunyuanImage-3.0 gets its own bridge rather than reusing
vllm_omni_bridge (which reads choices[0].message.content[0].image_url.url).
"""
import json
import logging
import time

import httpx
from fastapi import HTTPException

log = logging.getLogger(__name__)

IMAGE_TIMEOUT = 600.0  # 80B AR+diffusion on 8xH200 is slower than pure diffusion

# The repo's pretrain "image" chat template (bot_task="image").
_IMAGE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "<|startoftext|>{{ message['content'] }}"
    "{% endif %}"
    "{% endfor %}"
)


def _seed() -> int:
    return int(time.time() * 1000) % (10_000_000)


async def hunyuanimage_generate_image(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
    model: str,
    size: str = "1024x1024",
    n: int = 1,
    response_format: str = "b64_json",
    steps: int | None = None,
    cfg_scale: float | None = None,  # unused; kept for a uniform bridge signature
) -> dict:
    """Translate an OpenAI images request -> HunyuanImage-3.0 chat/completions,
    return an OpenAI images response {created, data:[{b64_json}]}."""
    try:
        w, h = (int(x) for x in size.split("x"))
    except Exception:
        w, h = 1024, 1024

    images = []
    for _ in range(max(1, int(n))):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": 1,
            "temperature": 0,
            "seed": _seed(),
            "chat_template": _IMAGE_TEMPLATE,
            "task_type": "hunyuan_image3",
            "task_extra_kwargs": {
                "diff_infer_steps": int(steps) if steps else 50,
                "use_system_prompt": "None",
                "bot_task": "image",
                "image_size": f"{h}x{w}",  # client uses height x width
            },
        }
        r = await client.post(
            f"{base_url}/v1/chat/completions", json=payload, timeout=IMAGE_TIMEOUT
        )
        if r.status_code != 200:
            log.error("hunyuanimage %d: %s", r.status_code, r.text[:400])
            raise HTTPException(502, f"HunyuanImage-3.0 returned {r.status_code}: {r.text[:200]}")
        b64 = _extract_image(r.json())
        if not b64:
            raise HTTPException(502, f"no image in HunyuanImage response: {json.dumps(r.json())[:200]}")
        if response_format == "b64_json":
            images.append({"b64_json": b64})
        else:
            images.append({"url": f"data:image/png;base64,{b64}"})
    log.info("hunyuanimage: generated %d image(s) for %s", len(images), model)
    return {"created": int(time.time()), "data": images}


def _extract_image(d: dict):
    """HunyuanImage-3.0 returns the base64 image at the top-level ``image`` key
    (per openai_client.py). Fall back to the vLLM-Omni-style location just in
    case a future build wraps it in choices[]."""
    val = d.get("image")
    if isinstance(val, str) and val:
        return val.split(",", 1)[1] if val.startswith("data:") else val
    # defensive fallback
    try:
        content = d["choices"][0]["message"]["content"]
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    return url.split(",", 1)[1] if url.startswith("data:") else url
        elif isinstance(content, str) and content.startswith("data:"):
            return content.split(",", 1)[1]
    except (KeyError, IndexError, TypeError):
        pass
    return None
