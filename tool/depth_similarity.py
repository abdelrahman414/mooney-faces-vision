"""
Experiment 2: "Mooney reconstruction?" (project slide 7) — does Depth Anything recover the same
3D shape from a degraded image as from the original photo?

For each of the 100 faces: depth map of the original vs depth map of each variant,
compared with Pearson correlation (1 = same shape, 0 = unrelated).

Control baseline: depth map of the original vs the depth map of a DIFFERENT person's original.
All faces have roughly similar shapes, so this tells us how high a correlation is "for free".
A variant only preserves shape if it beats that baseline.

Output: extra/depth_similarity.csv + printed summary
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "Original": ROOT / "deliverable/Original",
    "BlurOnly": ROOT / "extra/images/BlurOnly",
    "ThresholdOnly": ROOT / "extra/images/ThresholdOnly",
    "Mooney": ROOT / "deliverable/Mooney",
    "Inverted": ROOT / "extra/images/Inverted",
}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=dev)
names = sorted(p.name for p in SETS["Original"].glob("*.png"))
rng = np.random.default_rng(0)


def depth(path):
    d = np.array(pipe(Image.open(path).convert("RGB"))["predicted_depth"].squeeze().cpu(), np.float32)
    return cv2.resize(d, (168, 192)).ravel()


D = {k: [depth(v / n) for n in names] for k, v in SETS.items()}
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])

rows = []
for i, n in enumerate(names):
    row = {"file": n}
    for k in SETS:
        if k != "Original":
            row[k] = round(corr(D["Original"][i], D[k][i]), 3)
    subj = n.split("_")[1]
    j = rng.choice([x for x, m in enumerate(names) if m.split("_")[1] != subj])
    row["Baseline_other_person"] = round(corr(D["Original"][i], D["Original"][j]), 3)
    rows.append(row)

out = ROOT / "extra/depth_similarity.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

lines = []
for k in [c for c in rows[0] if c != "file"]:
    v = np.array([r[k] for r in rows])
    boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lines.append(f"{k:22s} mean r = {v.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
(ROOT / "extra/depth_similarity_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
