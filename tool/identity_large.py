"""
Experiment 1 (extended): the 8AFC identity test on ALL side-lit Extended Yale B images,
not just our 100, to get tighter confidence intervals (especially for the polarity effect).

Same selection rule as select_yaleb.py (azimuth 25..85 deg, elevation -20..45 deg, mean > 35),
same Mooney parameters (blur 3 px, 45 % white, native resolution), same FaceNet model and trial
design as identity_8afc.py. Images are generated in memory; nothing is added to deliverable/.

Output: extra/identity_large/accuracy.csv and paired_tests.txt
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
OUT = ROOT / "extra/identity_large"
BLUR, WHITE, R = 3.0, 45.0, 5
rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
imgs, subj = [], []
for r in pq.read_table(ROOT / "data/raw/yaleb.parquet").to_pylist():
    m = pat.search(r["image"]["path"])
    if not m:
        continue
    az, el = int(m.group(2)), int(m.group(3))
    if not (25 <= abs(az) <= 85 and -20 <= el <= 45):
        continue
    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None or g.mean() < 35:
        continue
    imgs.append(g)
    subj.append(m.group(1))
by_subj = defaultdict(list)
for i, s in enumerate(subj):
    by_subj[s].append(i)
print(f"{len(imgs)} side-lit images from {len(by_subj)} people")

variants = {
    "Original": lambda g: g,
    "BlurOnly": lambda g: cv2.GaussianBlur(g.astype(np.float32), (0, 0), BLUR).clip(0, 255).astype(np.uint8),
    "ThresholdOnly": lambda g: make_mooney(g, 0, WHITE, None),
    "Mooney": lambda g: make_mooney(g, BLUR, WHITE, None),
    "Inverted": lambda g: make_mooney(g, BLUR, WHITE, None, invert=True),
}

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


E = {k: embed([f(g) for g in imgs]) for k, f in variants.items()}

subjects = sorted(by_subj)
trials = []
for p in range(len(imgs)):
    targets = [t for t in by_subj[subj[p]] if t != p]
    for t in rng.choice(targets, min(3, len(targets)), replace=False):
        for _ in range(R):
            d_subj = rng.choice([s for s in subjects if s != subj[p]], 7, replace=False)
            trials.append((p, int(t), [int(rng.choice(by_subj[s])) for s in d_subj]))

per_probe = {}
rows = []
for gallery in variants:
    acc = defaultdict(list)
    for p, t, ds in trials:
        acc[p].append(int(np.argmax(E[gallery][[t, *ds]] @ E["Original"][p]) == 0))
    a = np.array([np.mean(acc[p]) for p in sorted(acc)])
    per_probe[gallery] = a
    boots = [rng.choice(a, len(a)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append({"probe": "Original", "gallery": gallery, "accuracy": round(a.mean(), 3),
                 "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "n_probes": len(a), "chance": 0.125})
    print(f"Original -> {gallery:<13} {a.mean():.3f}  [{lo:.3f}, {hi:.3f}]")

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

lines = [f"{len(imgs)} images, {len(by_subj)} people, {len(trials)} trials per condition"]
for a, b, label in [("Original", "BlurOnly", "effect of blur alone"),
                    ("Original", "ThresholdOnly", "effect of threshold alone"),
                    ("ThresholdOnly", "Mooney", "adding blur before threshold"),
                    ("Mooney", "Inverted", "polarity inversion")]:
    d = per_probe[a] - per_probe[b]
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lines.append(f"{label:30s} {a} - {b}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
                 + ("  (excludes 0)" if lo > 0 or hi < 0 else "  (includes 0)"))
for g in ("Mooney", "Inverted"):
    d = per_probe[g] - 0.125
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lines.append(f"Original->{g} minus chance: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
(OUT / "paired_tests.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Stricter check: images of the same person are not independent, so resample PEOPLE (38) instead of images.
probe_subj = np.array([subj[p] for p in sorted({t[0] for t in trials})])
people = sorted(set(probe_subj))
extra = []
for a, b, label in [("Mooney", "Inverted", "polarity inversion"), ("Original", "ThresholdOnly", "threshold alone"),
                    ("Original", "BlurOnly", "blur alone")]:
    d = per_probe[a] - per_probe[b]
    per_person = np.array([d[probe_subj == s].mean() for s in people])
    boots = [rng.choice(per_person, len(per_person)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    extra.append(f"[person-level bootstrap] {label:20s} {a} - {b}: {per_person.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
                 + f"  | people where {a} > {b}: {(per_person > 0).sum()}/{len(people)}")
with open(OUT / "paired_tests.txt", "a") as fh:
    fh.write("\n".join(extra) + "\n")
print("\n".join(extra))
