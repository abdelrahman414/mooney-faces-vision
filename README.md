# Mooney Faces: Evaluating Computer Vision Models

![tests](https://github.com/abdelrahman414/mooney-faces-vision/actions/workflows/tests.yml/badge.svg)

Do state-of-the-art vision models still "see" a face when shading is removed?
This project builds **Mooney images** (two-tone, black-and-white faces that humans can still
recognize) and tests four modern vision models on them.

Team project (2 members), course *Computational Visual Perception*, FAU Erlangen-Nürnberg, WS 2026/27.

## What is in here

| Script | What it does |
|---|---|
| `tool/select_yaleb.py` | Selects 100 side-lit faces (38 people) from Extended Yale B |
| `tool/mooney.py` | Mooney generator: grayscale → Gaussian blur → threshold. CLI + Gradio GUI |
| `tool/run_vision.py` | Runs 4 vision models on originals and Mooneys |
| `tool/analyze.py`, `tool/plots.py` | Summary numbers and figures |
| `tool/make_variants.py` | Ablation images: blur only, threshold only, inverted Mooney |
| `tool/identity_8afc.py`, `tool/identity_large.py` | 8-alternative forced-choice face identification with FaceNet |
| `tool/depth_similarity.py` | Does depth estimation recover the same 3D shape from a Mooney? |
| `tool/sweep.py` | Parameter sweep (blur × white %) |
| `tool/light_search.py`, `tool/pixel_light_search.py`, `tool/contrast_match.py`, `tool/fix_project_direction.py` | Extra ideas: lighting search and contrast matching before matching |
| `tool/build_human_experiment.py`, `tool/analyze_human.py` | A small browser-based human 8AFC experiment |

## Models tested

- **Depth Anything V2 Small**: monocular depth estimation
- **Qwen2.5-VL-3B-Instruct**: vision-language model (is there a face? where is the light?)
- **MediaPipe Face Landmarker**: face detection
- **SAM 2.1**: segmentation
- **FaceNet** (InceptionResnetV1, VGGFace2): identity matching

## Main results (100 faces, original vs. Mooney)

| | Original | Mooney |
|---|---|---|
| MediaPipe detects a face | 60 / 100 | 1 / 100 |
| Qwen2.5-VL says "face: yes" | 100 / 100 | 24 / 100 |
| SAM: largest mask covers | 88.6 % of image | 41.0 % of image |

- Depth Anything puts the **black** Mooney regions nearer in 79 / 100 images.
- FaceNet 8AFC identification on 825 side-lit images (chance = 12.5 %): about **92 %** on originals,
  **22 %** on Mooneys, **14 %** on inverted Mooneys. The threshold step, not the blur, causes most of the drop.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps facenet-pytorch==2.6.0

# Mooney images (CLI or GUI)
python tool/mooney.py batch input_dir/ output_dir/ --blur 4 --white 50
python tool/mooney.py gui
```

Run the unit tests (no dataset needed):

```bash
pip install numpy opencv-python-headless pytest
pytest -q
```

The dataset is not included. Put Extended Yale B (cropped) at `data/raw/yaleb.parquet` and the
MediaPipe model at `models/face_landmarker.task`, then run `tool/select_yaleb.py` and `tool/run_vision.py`.

## References

- Extended Yale B face database: Georghiades, Belhumeur & Kriegman (2001); Lee, Ho & Kriegman (2005).
- Mooney, C. M. (1957). Age in the development of closure ability in children.
