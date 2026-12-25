# Third-Party Notices

Generated from package metadata; this is not legal advice.

## Python Dependency Closure

Computed via `importlib.metadata` starting from `requirements.txt` and `pyproject.toml` (`46` installed runtime distributions in the Python 3.11 macOS environment). Packages whose reported license contains `GPL`, `AGPL`, `LGPL`, `MPL`, or `unknown` are flagged in the **Flag** column.

| Package | Version | License (per package metadata) | Flag | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `absl-py` | `2.5.0` | Apache-2.0 | | |
| `annotated-doc` | `0.0.5` | MIT | | |
| `annotated-types` | `0.8.0` | MIT | | |
| `anyio` | `4.14.2` | MIT | | |
| `certifi` | `2026.7.22` | MPL-2.0 | **MPL** | CA bundle used by MediaPipe / HTTP clients |
| `cffi` | `2.1.1` | MIT-0 | | |
| `click` | `8.4.2` | BSD-3-Clause | | |
| `cloudpickle` | `3.1.3` | BSD-3-Clause | | |
| `contourpy` | `1.3.3` | BSD License | | |
| `cycler` | `0.12.1` | BSD License | | |
| `ExifRead` | `3.5.1` | BSD-3-Clause (full notice in `License` field; no classifier) | | Verified 3-clause BSD notice in `.dist-info/METADATA` |
| `fastapi` | `0.141.1` | MIT | | |
| `flatbuffers` | `25.12.19` | Apache 2.0 | | |
| `fonttools` | `4.63.0` | MIT | | |
| `h11` | `0.16.0` | MIT | | |
| `idna` | `3.19` | BSD-3-Clause | | |
| `ImageHash` | `4.3.2` | 2-clause BSD License | | |
| `joblib` | `1.6.0` | BSD-3-Clause | | |
| `kiwisolver` | `1.5.0` | BSD License | | |
| `matplotlib` | `3.11.1` | Python Software Foundation License | | |
| `mediapipe` | `0.10.35` | Apache 2.0 | | |
| `narwhals` | `2.29.0` | MIT | | |
| `numpy` | `2.4.6` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | | |
| `opencv-contrib-python` | `5.0.0.93` | Apache 2.0 | | |
| `opencv-python` | `5.0.0.93` | Apache 2.0 | | |
| `packaging` | `26.3` | Apache-2.0 OR BSD-2-Clause | | |
| `pandas` | `3.0.5` | BSD License | | |
| `pillow` | `12.3.0` | MIT-CMU | | |
| `pycparser` | `3.0` | BSD-3-Clause | | |
| `pydantic` | `2.13.4` | MIT | | |
| `pydantic_core` | `2.46.4` | MIT | | |
| `pyparsing` | `3.3.2` | MIT | | |
| `python-dateutil` | `2.9.0.post0` | Dual License (BSD License / Apache Software License) | | Per `License` & `Classifier` metadata |
| `PyWavelets` | `1.9.0` | MIT AND BSD-3-Clause | | |
| `PyYAML` | `6.0.3` | MIT | | |
| `rawpy` | `0.27.0` | MIT | **LGPL** | Python wrapper is MIT; `rawpy` bundles LibRaw (`LGPL-2.1` / `CDDL-1.0`) |
| `scikit-learn` | `1.9.1` | BSD-3-Clause | | |
| `scipy` | `1.17.1` | BSD License | | |
| `six` | `1.17.0` | MIT | | |
| `sounddevice` | `0.5.6` | MIT | | |
| `starlette` | `1.6.0` | BSD-3-Clause | | |
| `threadpoolctl` | `3.8.0` | BSD-3-Clause | | |
| `typing_extensions` | `4.16.0` | PSF-2.0 | | |
| `typing-inspection` | `0.4.4` | MIT | | |
| `uvicorn` | `0.52.4` | BSD-3-Clause | | |

---

## Pretrained Model Files

The models are downloaded on first use into `models/` and are not committed to this repository.

| Model File | Source / Model Card | License | Notes |
| :--- | :--- | :--- | :--- |
| `face_detection_yunet_2023mar.onnx` | [opencv/opencv_zoo `face_detection_yunet`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) ([LICENSE](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE)) | **MIT License** | `LICENSE` in `models/face_detection_yunet/LICENSE` states: `MIT License Copyright (c) 2020 Shiqi Yu`. |
| `face_landmarker.task` | [MediaPipe Face Landmarker Docs](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) & [Hugging Face Model Card (`litert-community/MediaPipe-FaceLandmarker`)](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/raw/main/README.md) | **Apache-2.0** | Model card frontmatter states `license: apache-2.0`; Google Developers page footer states code samples are licensed under the `Apache 2.0 License`. |
| `aesthetic_clip_vitl14.safetensors` (optional) | Image encoder of OpenAI CLIP ViT-L/14, from [timm/vit_large_patch14_clip_224.openai](https://huggingface.co/timm/vit_large_patch14_clip_224.openai) ([openai/CLIP](https://github.com/openai/CLIP)) | **MIT License** (CLIP); repository metadata states `apache-2.0` | Converted to half precision on download. |
| same file, scoring head (optional) | [christophschuhmann/improved-aesthetic-predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor) `sac+logos+ava1-l14-linearMSE.pth` | **Apache-2.0** | Converted to half precision on download. |
| `portraitaes-4bit/` (optional) | [Junzou/PortraitAes](https://huggingface.co/Junzou/PortraitAes), based on Qwen3.5-9B ([junzhouxie/PortraitAes](https://github.com/junzhouxie/PortraitAes)) | **Apache-2.0** | Reduced to 4 bits on download. Its instructions for rating emotion are included unchanged in `src/culler/ai/prompts/portraitaes_emotion.txt`. |
