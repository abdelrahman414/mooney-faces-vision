"""
Experiment 3: "What is a good Mooney image?" (project slide 17) — how do the two Mooney
parameters change what the AI can still see?

Grid: white % x blur sigma. For every setting, Mooneys are generated in memory for
  - the 825 side-lit Yale B images -> FaceNet 8AFC identity accuracy (original probe -> Mooney gallery)
  - our 100 images                 -> MediaPipe face-detection rate
Paper 1 used 16 % white; we used 45 % white and blur 3.

Output: extra/sweep.csv and extra/sweep.png
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from facenet_pytorch import InceptionResnetV1

sys.path.insert(0, str(Path(__file__).parent))
from mooney import make_mooney  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WHITES = [10, 16, 25, 35, 45, 55, 65, 75, 90]
BLURS = [0, 1, 2, 3, 5, 8]
rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

# --- the 825 side-lit images (same rule as select_yaleb.py)
pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
imgs, subj = [], []
for r in pq.read_table(ROOT / "data/raw/yaleb.parquet").to_pylist():
    m = pat.search(r["image"]["path"])
    if not m or not (25 <= abs(int(m.group(2))) <= 85 and -20 <= int(m.group(3)) <= 45):
        continue
    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is not None and g.mean() >= 35:
        imgs.append(g)
        subj.append(m.group(1))
by_subj = defaultdict(list)
for i, s in enumerate(subj):
    by_subj[s].append(i)
subjects = sorted(by_subj)
trials = []
for p in range(len(imgs)):
    targets = [t for t in by_subj[subj[p]] if t != p]
    for t in rng.choice(targets, min(3, len(targets)), replace=False):
        for _ in range(2):
            d_subj = rng.choice([s for s in subjects if s != subj[p]], 7, replace=False)
            trials.append((p, int(t), [int(rng.choice(by_subj[s])) for s in d_subj]))
T = np.array([[t, *ds] for _, t, ds in trials])
P = np.array([p for p, _, _ in trials])

model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)


def embed(images):
    out = []
    for k in range(0, len(images), 128):
        xs = [np.repeat(((cv2.resize(g, (160, 160), interpolation=cv2.INTER_CUBIC).astype(np.float32) - 127.5) / 128)[None], 3, 0)
              for g in images[k:k + 128]]
        with torch.no_grad():
            out.append(model(torch.tensor(np.stack(xs)).to(dev)).cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


E0 = embed(imgs)

# --- MediaPipe on our 100 images
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402
det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")),
    num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))
ours = [cv2.imread(str(f), 0) for f in sorted((ROOT / "deliverable/Original").glob("*.png"))]


def mp_rate(images):
    hits = 0
    for g in images:
        rgb = cv2.cvtColor(cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
        hits += len(det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks) > 0
    return hits / len(images)


rows = []
for b in BLURS:
    for w in WHITES:
        Em = embed([make_mooney(g, b, w, None) for g in imgs])
        sims = np.einsum("tkd,td->tk", Em[T], E0[P])
        acc = float((sims.argmax(1) == 0).mean())
        mpr = mp_rate([make_mooney(g, b, w, None) for g in ours])
        rows.append({"blur": b, "white_pct": w, "facenet_8afc": round(acc, 3), "mediapipe_detect": round(mpr, 3)})
        print(f"blur {b:>2}  white {w:>2}%  FaceNet {acc:.3f}  MediaPipe {mpr:.2f}", flush=True)

with open(ROOT / "extra/sweep.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
