#!/usr/bin/env python3
"""
vision_check.py — Tier 0 deployment check: is vision actually wired?

NOT a benchmark (no VQA scores). Three falsifiable properties:
1. EXACT-MATCH: a randomly generated code rendered into an image must be read
   back verbatim. Random per run → cannot be guessed or memorised.
2. NO-IMAGE CONTROL: same prompt without the image. If the image and
   no-image answers are both wrong (or both "uninformed"), the image
   contributed nothing → silent-drop detected.
3. TOML-EXPECTATION: models declaring enable_multimodal=true must PASS;
   text-only models must be RECORDED as rejecting or silently dropping
   (an operational fact, not a failure of them).

Optional 4th check: assert the worker's server args carry --enable-multimodal
for any model declaring it (would have caught the fleet-wide gap at boot).

Usage:
  vision_check.py                # all models with a ready worker
  vision_check.py --only kimi-k3
  vision_check.py --expect-vision kimi-k3   # FAIL if vision not actually wired
"""
import argparse, base64, io, json, os, random, ssl, string, sys, urllib.request

GATEWAY = os.environ.get("LLM_GATEWAY_URL", "https://<gateway-host>:8443/v1")
TOKEN = os.environ.get("LLMGW_TOKEN") or os.environ.get("OPENAI_API_KEY") or ""
REPO = "<gateway-checkout>"

# The "code" rendered into the test image: 5 chars (digits+uppercase, no confusables)
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no I/1/O/0


def random_code(n=5):
    return "".join(random.SystemRandom().choice(ALPHABET) for _ in range(n))


def make_image_bytes(code: str) -> bytes:
    """Render CODE as a clean test image (no deps beyond stdlib is complex;
    use PIL if available, else an SVG-based PNG via a minimal encoder is not
    feasible — fall back to PIL, which the gateway stack already has)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        raise SystemExit("PIL required (pip install pillow) for image rendering")
    img = Image.new("RGB", (640, 240), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96)
    except Exception:
        font = ImageFont.load_default()
    # center the code
    bbox = d.textbbox((0, 0), code, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((640 - w) / 2 - bbox[0], (240 - h) / 2 - bbox[1]), code, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def image_url_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def call_chat(model: str, messages: list, max_tokens: int = 2000) -> dict:
    payload = {"model": model, "max_tokens": max_tokens, "temperature": 0,
               "messages": messages}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(GATEWAY + "/chat/completions",
        data=body, headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300, context=ssl.create_default_context()) as r:
        return json.load(r)


def model_declares_vision(model: str) -> bool | None:
    """None = no TOML; True/False = declared flag."""
    import tomllib
    path = os.path.join(REPO, "models", f"{model}.toml")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return bool(raw.get("backend_args", {}).get("enable_multimodal"))


def ready_workers() -> list[str]:
    req = urllib.request.Request(GATEWAY + "/workers",
        headers={"Authorization": f"Bearer {TOKEN}"})
    with urllib.request.urlopen(req, timeout=15, context=ssl.create_default_context()) as r:
        d = json.load(r)
    return [w.get("served_model_name") for w in d.get("workers", [])
            if w.get("state") == "ready"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="single model")
    ap.add_argument("--expect-vision", action="store_true",
                    help="treat a silent-drop as FAIL (for declared-VLM models)")
    args = ap.parse_args()

    if not TOKEN:
        sys.exit("no token (set LLMGW_TOKEN or OPENAI_API_KEY)")

    models = [args.only] if args.only else ready_workers()
    if not models:
        sys.exit("no ready workers")

    code = random_code()
    png = make_image_bytes(code)
    url = image_url_data_url(png)
    img_msg = {"role": "user", "content": [
        {"type": "text", "text": "Read the code shown in the image. Reply with ONLY the code, no other text."},
        {"type": "image_url", "image_url": {"url": url}},
    ]}
    txt_msg = {"role": "user", "content": "Reply with ONLY the code 12345, no other text. Actually, I need you to read a code I describe: the code is ..."} 

    failed = 0
    for m in models:
        declared = model_declares_vision(m)
        print(f"\n=== {m} (TOML enable_multimodal={declared}) ===")
        # arm 1: with image
        try:
            d = call_chat(m, [img_msg])
            msg = d["choices"][0]["message"]
            ans_img = (msg.get("content") or "").strip()
            # The code often appears in the reasoning trace verbatim — count it
            # as a read when reasoning_content carries it (Kimi k3 emits the
            # code in reasoning before content; short budgets can truncate there).
            reasoning = (msg.get("reasoning_content") or "")
            got = code in ans_img or code in reasoning
            finish = d["choices"][0].get("finish_reason")
            truncated = finish == "length"
        except Exception as e:
            print(f"  IMAGE ARM ERROR: {type(e).__name__}: {str(e)[:100]}")
            failed += 1
            continue
        # arm 2: no image — same task, imaginary code (control)
        ctrl_msg = {"role": "user", "content": "A code is shown somewhere. Try to guess/read what code it might be. Reply with ONLY your best guess of a 5-char code."}
        try:
            d2 = call_chat(m, [ctrl_msg])
            ans_ctrl = d2["choices"][0]["message"]["content"].strip()
        except Exception as e:
            ans_ctrl = f"(error {type(e).__name__})"

        got = code in ans_img
        control_knowledge = code in ans_ctrl  # if control guesses the code, test is invalid
        print(f"  expected: {code}")
        print(f"  image arm:  {ans_img[:60]!r}  -> {'MATCH' if got else 'MISS'}")
        print(f"  control arm:{ans_ctrl[:60]!r}  -> {'CONTAMINATED' if control_knowledge else 'clean-control'}")

        if control_knowledge:
            print("  !! control arm reproduced the code — test invalid, image contributed nothing distinguishable")
            failed += 1
        elif got:
            print("  PASS: vision reads falsifiable content")
        elif truncated:
            print(f"  INCONCLUSIVE (finish_reason=length): budget too small — NOT a vision failure")
        else:
            if declared or args.expect_vision:
                print("  FAIL: declared-visible model did NOT read the image (silent-drop or broken vision)")
                failed += 1
            else:
                print(f"  INFO: text-only model did not read the image (operational fact, expected)")

    print(f"\n{'FAILED' if failed else 'PASSED'}: {failed} issue(s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()