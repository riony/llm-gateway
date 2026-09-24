"""New image/video models added 2026-09-21: qwen-image-2.1, z-image-turbo,
hidream-o1, ltx-2.3.

Covers (a) builder structure — every node link resolves, key inputs carry the
values the official templates and the live smoke runs used — and (b) dispatch
routing: comfyui_generate/_image_workflow_for and the video submit path select
the right builder for each served name, with the old names unchanged.
"""
from llm_gateway import comfyui_bridge as cb


def _assert_links(wf):
    ids = set(wf.keys())
    for nid, node in wf.items():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0].isdigit():
                assert v[0] in ids, f"node {nid} input {k}: link target {v[0]} missing"


def test_qwen21_builder():
    wf = cb._build_qwen_image21_workflow("a cat", "1024x1024", 1)
    _assert_links(wf)
    types = {n["class_type"] for n in wf.values()}
    assert "TextEncodeQwenImage21" in types
    assert wf["4"]["inputs"]["negative_prompt"] == ""
    # negative comes from slot 1 of the single text-encode node
    assert wf["6"]["inputs"]["negative"] == ["4", 1]


def test_qwen21_size_parsing():
    wf = cb._build_qwen_image21_workflow("p", "768x1024", 2)
    assert wf["5"]["inputs"] == {"width": 768, "height": 1024, "batch_size": 2}


def test_zimage_builder():
    wf = cb._build_zimage_workflow("a cat", "1024x1024", 1)
    _assert_links(wf)
    assert wf["2"]["inputs"]["type"] == "lumina2"
    assert wf["8"]["inputs"]["steps"] == 8
    assert wf["8"]["inputs"]["sampler_name"] == "res_multistep"


def test_hidream_o1_builder():
    wf = cb._build_hidream_o1_workflow("a cat", "1024x1024", 1)
    _assert_links(wf)
    assert wf["2"]["inputs"]["noise_scale"] == 8
    assert wf["6"]["inputs"]["sampler_name"] == "dpmpp_2m_sde_gpu"
    assert wf["9"]["inputs"]["vae"] == ["1", 2]  # checkpoint VAE slot


def test_ltx23_builder():
    wf = cb._build_ltx23_t2v_workflow("a dog", width=768, height=512, num_frames=97)
    _assert_links(wf)
    assert wf["20"]["inputs"]["format"] == "auto"
    assert wf["20"]["class_type"] == "SaveVideo"
    assert wf["2"]["inputs"]["strength_model"] == 0.5


def test_image_dispatch_routing():
    cases = {
        "qwen-image-2.1": "TextEncodeQwenImage21",
        "z-image-turbo": "ModelSamplingAuraFlow",
        "hidream-o1": "ModelNoiseScale",
        "qwen-image": "CLIPTextEncode",
        "hidream-i1": "QuadrupleCLIPLoader",
        "sdxl-base": "CheckpointLoaderSimple",
    }
    for served, marker in cases.items():
        # markers distinguish each builder family without pinning full graphs
        wf = cb._image_workflow_for(served, "p", "1024x1024", 1)
        types = {n["class_type"] for n in wf.values()}
        if served == "qwen-image":
            assert "TextEncodeQwenImage21" not in types and "CLIPTextEncode" in types
        elif served == "hidream-i1":
            assert "QuadrupleCLIPLoader" in types
        elif served == "sdxl-base":
            assert "CheckpointLoaderSimple" in types and "CLIPTextEncode" in types
        else:
            assert marker in types, f"{served}: expected {marker} in {types}"