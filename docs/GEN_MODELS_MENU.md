# Open-Weight Image & Video Generation Models for the H200 Demo (an internal client / ComfyUI)

*Research compiled mid-2026 via multi-source web research + 3-vote adversarial verification (69/75 claims upheld). Sources listed at the end. Baseline in an internal client today: **SDXL 1.0** (image), **LTX-Video** (video).*

## TL;DR — the key reframe

**Almost every open image/video model fits on a SINGLE H200 (141 GB).** Unlike LLMs, diffusion/DiT generators are small: the biggest mainstream open models are 14–32B and sit at 22–65 GB in bf16, ~half that in fp8. So the "2 / 4–6 / 8 GPU" tiers are **NOT "the model needs that many GPUs."** They are:

- **Throughput** — run N ComfyUI instances to serve a class of students concurrently (SwarmUI / ComfyUI-Distributed), OR
- **Latency** — split *one* generation across GPUs for ~1.8–2× speedup (needs **xDiT** or **Raylight** — *not* stock ComfyUI), OR
- **The one genuine exception:** **HunyuanImage-3.0** (80B MoE) actually needs **≥3×80 GB** GPUs.

So think **quality tiers on 1 H200**, and use extra H200s for **more students at once**.

---

## IMAGE — tiered menu

| Tier | Model | Params | VRAM (bf16 / fp8) | Fits | License | ComfyUI | Quality signal |
|---|---|---|---|---|---|---|---|
| **Small / fast** | **Z-Image-Turbo** (Alibaba, Nov 2025) | 6B distilled S3-DiT | ~16 GB | 1 GPU (huge headroom) | **Apache-2.0** ✅ | yes | Sub-second on H800 (8–9 steps); SOTA-among-open on Alibaba AI Arena Elo |
| *(baseline)* | **SDXL 1.0** *(current)* | 3.5B | ~12 GB | 1 GPU | OpenRAIL++ | native | **Lowest-ranked open**, Artificial Analysis arena ELO ~872 (#131) → clear upgrade headroom |
| **Small commercial** | **FLUX.2 [klein] 4B** (BFL, Jan 2026) | 4B + 4B text enc | ~13 / ~8–9 GB | 1 GPU | **Apache-2.0** ✅ | native | 4-step distilled; FLUX.2 quality family, commercially usable |
| **Medium / all-round** | **Qwen-Image** (Alibaba, Aug 2025) | 20B MMDiT + 7B enc | fits 1 H200 | 1 GPU | **Apache-2.0** ✅ | yes | **SOTA on GenEval + DPG (~88.3) + OneIG**; arena ELO ~1057 (#91); **best-in-class text rendering (EN+CN)** |
| **Large / quality** | **FLUX.2 [dev]** (BFL, Nov 2025) | 32B | ~64 / ~32 GB | 1 GPU | **Non-commercial** ⚠️ | native | **#1 open model** on Artificial Analysis image arena (ELO ~1153, #35 overall) |
| **Frontier** | **HunyuanImage-3.0** (Tencent, Sep 2025; Distilled Jan 2026) | 80B MoE (13B active, 64 exp) | **needs ≥3×80 GB** (Instruct: 8×) | **4–6 or 8 GPUs** ✅ | open weights (check card) | via xDiT/Raylight | 2nd-best open on arena (~1120); strong GSB human-eval; autoregressive (not DiT) |

**Recommended image defaults:**
- **Demo default (best quality/commercial balance): Qwen-Image** — Apache-2.0, one H200, top open benchmarks, and the text-rendering "wow factor" demos beautifully (posters, signs, Chinese text).
- **Fastest for a live class: Z-Image-Turbo** — sub-second, Apache-2.0, so 30 students can each generate without queueing.
- **Highest visual quality (if non-commercial is OK for a lecture): FLUX.2 [dev]** — the best-looking open images.
- **Frontier "look how big it gets": HunyuanImage-3.0** — the only image model that actually justifies 4–8 H200s.

---

## VIDEO — tiered menu

| Tier | Model | Params | VRAM (fp16 / fp8) | Fits | License | ComfyUI | Quality signal |
|---|---|---|---|---|---|---|---|
| **Small / fast** | **LTX-Video 13B** *(current baseline)* | 13B | 16 GB min | 1 GPU | **Apache-2.0** ✅ | yes | **Fastest open** — 5s/720p in ~1–2 min on a 4090 (far faster on H200) |
| **Small** | **Wan 2.2 TI2V-5B** (Alibaba) | 5B dense | ~12 / 6–8 GB (8 GB w/ offload) | 1 GPU | **Apache-2.0** ✅ | native (build 0.3.46+) | 5s/720p; great low-VRAM option |
| **Medium / large ★** | **Wan 2.2 T2V/I2V-A14B** (Alibaba) | 27B MoE, 14B active | ~54–65 / ~22–26 GB | 1 GPU | **Apache-2.0** ✅ | native, fp8_scaled | **#1 open on VBench (84.7%)**, up from Wan 2.1's 83.1% |
| **Large alt** | **HunyuanVideo 1.5** (Tencent) | 13B | 24 GB rec (60 GB+ full for v1) | 1 GPU | **Apache-2.0** ✅ | yes | VBench visual-quality sub-score **96.4%** |
| **Frontier / quality+audio** | **LTX-2** (Lightricks) | 14B video + 5B audio DiT | 80 GB+ (32 GB fp8) | 1 GPU | **Dual: non-commercial / paid** ⚠️ | yes | Native **synchronized audio+video**; distilled ~4 s on H100 (8 steps) |

Others surfaced: **Mochi-1** (Genmo, 10B, Apache-2.0, 480p only), **CogVideoX** (Zhipu, 2B Apache / 5B restricted, 16–24 GB), **Open-Sora 2.0** (near-HunyuanVideo quality). *Closed leaders for context (not usable here): HappyHorse-1.0, Seedance 2.0, Kling 3.0 Pro top the video arena.*

**Recommended video defaults:**
- **Demo default (quality + Apache-2.0 + native ComfyUI): Wan 2.2 T2V-A14B** — the best open video quality (VBench #1), fits one H200, commercially clean. **This is the upgrade from your LTX-Video baseline.**
- **Fastest for a live class: keep LTX-Video** (or Wan 2.2 5B) — 1–2 min clips so the demo doesn't stall.
- **"Adds sound": LTX-2** — synchronized audio+video is a strong demo moment (mind the non-commercial license for anything beyond a lecture).

---

## Multi-GPU reality (verified — important for the 2/4-6/8 tiers)

- **Stock ComfyUI runs one generation on one GPU.** It does not natively split a single job across GPUs.
- **`ComfyUI-MultiGPU`** distributes *components* (UNet/CLIP/VAE) across GPUs/CPU to relieve VRAM — but steps still run **sequentially**; it does **not** speed up one generation. (Supports SDXL, FLUX, LTX-Video, HunyuanVideo.)
- **`ComfyUI-Distributed` / SwarmUI** = **throughput**: many separate generations across GPUs (ideal for a class). Only *upscaling* is truly split per-tile across GPUs.
- **`xDiT`** = true single-generation multi-GPU via drop-in nodes (`XDiTUNetLoader`, `XDiTSamplerCustomAdvanced`); **~2× latency cut on 2 GPUs for FLUX.1**, quality-preserving; supports 25+ DiT models (FLUX 1/2/klein, SD3, PixArt, SANA, Qwen-Image, HunyuanVideo/1.5, CogVideoX, Wan). PipeFusion core method was accepted at NeurIPS 2025.
- **`Raylight`** = single-generation multi-GPU via USP + FSDP + Ray; **~1.76–1.78× on 2 GPUs** (sublinear); supports Wan 2.1/2.2, HunyuanVideo, LTX-2, Qwen-Image, FLUX, SDXL. FSDP also lets GPUs **pool VRAM** to run models that OOM on one card.

**Practical mapping for the demo:**

| GPU tier | What to actually do |
|---|---|
| **1 H200** | Run any tier S–L model. This is the default demo unit. |
| **2 H200** | Either 2× throughput (two students/jobs at once) **or** xDiT/Raylight for ~1.8–2× faster single clip. |
| **4–6 H200** | Classroom throughput (4–6 concurrent generations via ComfyUI-Distributed/SwarmUI), **or** run **HunyuanImage-3.0** base (needs ≥3×80 GB). |
| **8 H200** | Max classroom throughput, **or** HunyuanImage-3.0 **Instruct** (needs 8×80 GB) as the "frontier" showpiece. |

---

## Suggested S / M / L / Frontier demo set to wire into an internal client

| Slot | Image | Video |
|---|---|---|
| **Small** | Z-Image-Turbo (Apache, sub-second) | LTX-Video (current) / Wan 2.2 5B |
| **Medium** | **Qwen-Image** (Apache, SOTA benchmarks) ← default | **Wan 2.2 T2V-A14B** (Apache, VBench #1) ← default |
| **Large** | FLUX.2 [dev] (best quality, non-commercial) | HunyuanVideo 1.5 |
| **Frontier** | HunyuanImage-3.0 (80B MoE, genuinely 4–8 GPU) | LTX-2 (audio+video) |

**Wiring notes:** Each is a ComfyUI checkpoint + workflow. Add a `models/<name>.toml` (`backend = comfyui`, `model_type = image_gen`/`video_gen`, weights on shared storage) mirroring the existing `sdxl-base`/`ltx-video` TOMLs, download weights via a `download_gen_weights.pbs`-style PBS job, add the served name to a group's serving list, and the model appears in an internal client's dropdown. Qwen-Image and Wan 2.2 are **ComfyUI-native** (Wan 2.2 needs ComfyUI ≥0.3.46). HunyuanImage-3.0 is the only one needing an xDiT/Raylight multi-GPU worker rather than a single-GPU `worker.pbs`.

---

## Sources
- Artificial Analysis image arena — https://artificialanalysis.ai/image/arena
- VBench leaderboard — https://huggingface.co/spaces/Vchitect/VBench_Leaderboard
- Wan 2.2 (GitHub) — https://github.com/Wan-Video/Wan2.2 ; Wan 2.1 — https://github.com/Wan-Video/Wan2.1
- Wan 2.2 ComfyUI docs — https://docs.comfy.org/tutorials/video/wan/wan2_2
- Wan 2.2 VRAM — https://willitrunai.com/blog/wan-2-2-vram-requirements ; https://www.thundercompute.com/blog/wan-2-2-comfyui-ai-video-model
- Qwen-Image technical report — https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/Qwen_Image.pdf ; arXiv https://arxiv.org/pdf/2508.02324
- FLUX.2 — https://venturebeat.com/technology/black-forest-labs-launches-open-source-flux-2-klein-to-generate-ai-images-in ; https://localaimaster.com/blog/flux-2-local-setup-guide
- Z-Image-Turbo — https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- HunyuanImage-3.0 — https://github.com/Tencent-Hunyuan/HunyuanImage-3.0
- LTX / video model comparison — https://ltx.io/blog/best-open-source-video-generation-models ; https://www.aimagicx.com/blog/open-source-ai-video-models-comparison-2026
- xDiT — https://github.com/xdit-project/xDiT ; ComfyUI integration https://medium.com/@xditproject/supercharge-your-aigc-experience-leverage-xdit-for-multiple-gpu-parallel-in-comfyui-flux-1-54b34e4bca05 ; PipeFusion paper https://arxiv.org/html/2411.01738
- Raylight — https://github.com/komikndr/raylight ; ComfyUI-MultiGPU — https://www.runcomfy.com/comfyui-nodes/ComfyUI-MultiGPU ; ComfyUI-Distributed — https://github.com/robertvoy/ComfyUI-Distributed
- ComfyUI multi-GPU discussion — https://github.com/Comfy-Org/ComfyUI/discussions/4139
- Video benchmarks leaderboard — https://awesomeagents.ai/leaderboards/video-generation-benchmarks-leaderboard/

*Caveat: some VRAM/latency figures are community-reported (blogs) rather than vendor specs, and arena ELO/VBench numbers drift as leaderboards update — treat the rankings as "as of mid-2026" and re-check the two arena/VBench links before quoting exact numbers in a lecture.*
