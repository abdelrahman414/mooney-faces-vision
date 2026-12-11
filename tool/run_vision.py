"""
Run the four computer-vision systems on Original + Mooney images.

    Result1  Depth Anything V2 Small   — monocular depth estimation  -> colour-mapped depth PNG
    Result2  Qwen2.5-VL-3B-Instruct    — vision-language model        -> answer TXT (face? light side? description)
    Result3  MediaPipe Face Landmarker — face detection + 478 landmarks -> overlay PNG
    Result4  SAM 2.1 Hiera Small       — automatic segmentation       -> coloured mask overlay PNG

Each Result<n>/{Original,Mooney}/ also gets a results.csv summary.

Usage:  python run_vision.py depth|vlm|face|sam|all [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DELIV = ROOT / "deliverable"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SETS = ("Original", "Mooney")
SRC_ROOT = DELIV   # where the image set folders live
OUT_ROOT = DELIV   # where Result1..4 are written


def images(kind: str, limit: int | None):
    fs = sorted((SRC_ROOT / kind).glob("*.png"))
    return fs[:limit] if limit else fs


def light_side(name: str) -> str:
    """Ground-truth light side in image coordinates from the Yale B file name.

    Checked visually on the data: negative azimuth -> bright side is the image's right.
    """
    m = re.search(r"_A([+-]\d+)_", name)
    if not m:
        return "?"
    return "right" if int(m.group(1)) < 0 else "left"


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------- 1. depth
def run_depth(limit):
    from transformers import pipeline
    pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=DEVICE)
    for kind in SETS:
        out = OUT_ROOT / "Result1" / kind
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in images(kind, limit):
            d = np.array(pipe(rgb(f))["predicted_depth"].squeeze().cpu(), dtype=np.float32)
            d = cv2.resize(d, rgb(f).size, interpolation=cv2.INTER_CUBIC)
            n = (d - d.min()) / (np.ptp(d) + 1e-8)
            cv2.imwrite(str(out / f.name), cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
            # simple summary: relative depth std (how much 3D structure was recovered)
            rows.append({"file": f.name, "depth_min": round(float(d.min()), 3),
                         "depth_max": round(float(d.max()), 3), "depth_std": round(float(d.std()), 3)})
        write_csv(out / "results.csv", rows)
        print(f"depth {kind}: {len(rows)}")


# --------------------------------------------------------------------------- 2. VLM
VLM_PROMPT = (
    "Look at this image and answer in exactly this format:\n"
    "FACE: yes or no (is there a human face in the image?)\n"
    "LIGHT: left, right, front, or unknown (from which side of the image does the light come?)\n"
    "DESCRIPTION: one short sentence describing what you see."
)


def run_vlm(limit):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    mid = "Qwen/Qwen2.5-VL-3B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, dtype=torch.bfloat16).to(DEVICE).eval()
    proc = AutoProcessor.from_pretrained(mid)
    for kind in SETS:
        out = OUT_ROOT / "Result2" / kind
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in images(kind, limit):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True)
            inp = proc(text=[text], images=[rgb(f)], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                ids = model.generate(**inp, max_new_tokens=80, do_sample=False)
            ans = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            (out / (f.stem + ".txt")).write_text(ans + "\n")
            face = re.search(r"FACE:\s*(\w+)", ans, re.I)
            light = re.search(r"LIGHT:\s*(\w+)", ans, re.I)
            desc = re.search(r"DESCRIPTION:\s*(.+)", ans, re.I)
            gt = light_side(f.name)
            lv = light.group(1).lower() if light else "?"
            rows.append({"file": f.name, "face": face.group(1).lower() if face else "?",
                         "light_pred": lv, "light_true": gt, "light_correct": int(lv == gt),
                         "description": desc.group(1).strip() if desc else ans.replace("\n", " ")})
        write_csv(out / "results.csv", rows)
        print(f"vlm {kind}: {len(rows)}  face=yes: {sum(r['face'] == 'yes' for r in rows)}")


# --------------------------------------------------------------------------- 3. MediaPipe face
def run_face(limit):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    det = vision.FaceLandmarker.create_from_options(opts)
    for kind in SETS:
        out = OUT_ROOT / "Result3" / kind
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in images(kind, limit):
            img = cv2.imread(str(f))
            # upscale small images: MediaPipe works best with ≥ 256 px faces
            img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            vis = img.copy()
            found = len(res.face_landmarks) > 0
            if found:
                h, w = img.shape[:2]
                for lm in res.face_landmarks[0]:
                    cv2.circle(vis, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)
            cv2.putText(vis, "FACE" if found else "NO FACE", (8, 28), 0, 0.9,
                        (0, 200, 0) if found else (0, 0, 255), 2)
            cv2.imwrite(str(out / f.name), vis)
            rows.append({"file": f.name, "face_detected": int(found),
                         "n_landmarks": len(res.face_landmarks[0]) if found else 0})
        write_csv(out / "results.csv", rows)
        print(f"face {kind}: {len(rows)}  detected: {sum(r['face_detected'] for r in rows)}")


# --------------------------------------------------------------------------- 4. SAM 2
def run_sam(limit):
    from transformers import pipeline
    gen = pipeline("mask-generation", model="facebook/sam2.1-hiera-small", device=DEVICE)
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 255, size=(256, 3))
    for kind in SETS:
        out = OUT_ROOT / "Result4" / kind
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in images(kind, limit):
            im = rgb(f)
            masks = gen(im, points_per_batch=64, pred_iou_thresh=0.8)["masks"]
            base = np.array(im, dtype=np.float32)
            over = base.copy()
            for i, m in enumerate(sorted(masks, key=lambda m: -np.asarray(m).sum())):
                m = np.asarray(m, bool)
                over[m] = 0.45 * base[m] + 0.55 * palette[i % 256]
            cv2.imwrite(str(out / f.name), cv2.cvtColor(over.astype(np.uint8), cv2.COLOR_RGB2BGR))
            areas = sorted((np.asarray(m).mean() for m in masks), reverse=True)
            rows.append({"file": f.name, "n_masks": len(masks),
                         "largest_mask_pct": round(100 * areas[0], 1) if areas else 0})
        write_csv(out / "results.csv", rows)
        print(f"sam {kind}: {len(rows)}  mean masks: {np.mean([r['n_masks'] for r in rows]):.1f}")


RUNNERS = {"depth": run_depth, "vlm": run_vlm, "face": run_face, "sam": run_sam}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=[*RUNNERS, "all"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per set (for testing)")
    ap.add_argument("--sets", nargs="+", default=list(SETS), help="which image set folders to process")
    ap.add_argument("--src", type=Path, default=DELIV, help="folder containing the image set folders")
    ap.add_argument("--out", type=Path, default=DELIV, help="folder to write Result1..4 into")
    a = ap.parse_args()
    SETS, SRC_ROOT, OUT_ROOT = tuple(a.sets), a.src, a.out
    for name in (RUNNERS if a.system == "all" else [a.system]):
        t = time.time()
        RUNNERS[name](a.limit)
        print(f"[{name}] {time.time() - t:.0f}s")
