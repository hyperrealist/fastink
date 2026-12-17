# Dependencies and licenses (v0.0.1)

fastink is MIT-licensed. It ships no third-party packages and no model weights: its PyPI package declares the packages
it needs (mlx, mlx-metal, mlx-vlm, transformers, tokenizers and tiktoken pinned, the rest with lower bounds),
`requirements-qwen4.txt` pins the whole tested environment, and the model is downloaded on your machine. The license of
each pinned package below is read from its installed metadata (`License-Expression`, else its trove classifiers) on
2026-12-17. Nothing here is legal advice; check the packages' own terms.

- **No copyleft package with obligations on fastink's own code.** certifi and tqdm include MPL-2.0 (file-level copyleft;
  it applies to changes to their own files, which fastink does not make).
- **The model** (mlx-community/Qwen4-35B-A3B-oQ4e-mtp, from Qwen/Qwen4-35B-A3B) is Apache-2.0 per its model card.
  `fastink prepare` (fastq4/prepare.py) downloads it from Hugging Face and rearranges its bytes locally;
  `fastq4/qwen4_manifest.json` holds only file names, sizes and SHA-256 hashes.
- **Code reproduced from MLX and mlx-vlm** (both MIT): see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- Several packages (audio, OpenCV, datasets) come in through mlx-vlm 0.8.3's own requirements; the text-only engine
  does not use them.

| Package | Version | License |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| certifi | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) |
| cffi | 2.1.1 | MIT-0 |
| charset-normalizer | 3.5.3 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause |
| datasets | 5.2.0 | Apache Software License |
| dill | 0.4.1 | BSD License |
| fastapi | 0.165.1 | MIT |
| filelock | 4.3.3 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT License |
| hf-xet | 1.8.0 | Apache-2.0 |
| httpcore | 1.0.9 | BSD-3-Clause |
| httpcore2 | 2.18.0 | BSD-3-Clause |
| httpx | 0.29.0 | BSD-3-Clause |
| httpx2 | 2.18.0 | BSD-3-Clause |
| huggingface_hub | 2.6.0 | Apache Software License |
| idna | 3.21 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| kernels | 0.19.1 | Apache-2.0 |
| llguidance | 1.9.1 | MIT |
| markdown-it-py | 4.3.0 | MIT License |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT License |
| miniaudio | 1.73 | MIT |
| mlx | 0.32.5 | MIT |
| mlx-audio | 0.6.9 | MIT |
| mlx-metal | 0.32.5 | MIT |
| mlx-vlm | 0.8.3 | MIT License |
| multiprocess | 0.70.19 | BSD License |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| opencv-python | 5.1.0.95 | Apache Software License |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pandas | 3.1.2 | BSD-3-Clause |
| pillow | 13.0.0 | MIT-CMU |
| pyarrow | 26.0.1 | Apache-2.0 |
| pycparser | 3.12 | BSD-3-Clause |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| PyYAML | 6.0.4 | MIT License |
| regex | 2026.12.2 | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | Apache Software License |
| rich | 15.0.0 | MIT License |
| safetensors | 0.8.0 | Apache Software License |
| scipy | 1.18.1 | BSD License |
| sentencepiece | 0.2.3 | Apache-2.0 |
| shellingham | 1.5.4 | ISC License (ISCL) |
| sounddevice | 0.5.6 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| tiktoken | 0.14.0 | MIT License |
| tokenizers | 0.23.3 | Apache Software License |
| tomlkit | 0.15.3 | MIT |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| transformers | 5.26.0 | Apache 2.0 License |
| truststore | 0.10.5 | MIT |
| typer | 0.29.3 | MIT |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 |
| urllib3 | 2.8.0 | MIT |
| uvicorn | 0.55.0 | BSD-3-Clause |
| websockets | 17.4 | BSD-3-Clause |
| xxhash | 4.1.0 | BSD-2-Clause |
