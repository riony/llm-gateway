# SGLang v1.0.0 contract snapshot

Generated on 15 Dec 2026 by `scripts/dev/sglang_contract_snapshot.py`, which parses the
`sglang` package source and never imports or runs it. Do not hand-edit these files.
Regenerate them for a new image and review the diff.

- **Image:** `/MODEL_STORE/llm-apps/containers/sglang_v1000.sif`
  - `lmsysorg/sglang:v1.0.0`
  - `SGLANG_BUILD_COMMIT` 168f85b3a1d85935da845cef2dd7fdd777329db1
  - 13,738,340,352 bytes, pulled 15 Dec 2026 09:29.
- **Source:** `sgl-workspace/sglang/python/sglang`, taken out read-only with
  `unsquashfs -o 53248` (the squashfs partition offset) over a read-only sshfs mount.
- **Versions in the image:**
  - sglang 1.0.0
  - torch 2.14.1+cu130
  - flashinfer 0.7.4
  - sglang-kernel 0.4.11
  - triton 3.8.0
  - transformers 5.19.0
  - CUDA runtime 13.0.96
  - Python 3.12 (venv `/opt/sglang`, first on PATH)
- **Licence:** `auth_levels.json` is copied verbatim from SGLang (Apache-2.0). The other files
  are lists of names derived from its source.
- **Used by:** `gateway/tests/test_sglang_contract.py`.

`options.txt` holds every option argparse registers, the removed ones included. SGLang
registers each `REMOVED_FLAGS` key as an exact option that stops startup, so argparse matches
the key exactly instead of reading it as an abbreviation of a longer option.
