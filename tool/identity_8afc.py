"""
8-alternative forced-choice (8AFC) identity test — a small replication of Egger et al. (Paper 1).

Model: FaceNet (InceptionResnetV1) trained on VGGFace2 — never trained on Mooney images,
like VGG-Face in the paper.

Trial: one PROBE image of person S, and a GALLERY of 8 images:
       1 target  = a DIFFERENT photo of S (different light direction)
       7 distractors = photos of 7 other people
The model picks the gallery image whose embedding has the highest cosine similarity
to the probe. Chance = 1/8 = 12.5 %.

Probe and gallery can each be Original / Mooney / Inverted / BlurOnly / ThresholdOnly.
Each probe image is used with every other photo of the same person as target and
R random distractor sets, so every condition has a few thousand trials.

Writes extra/identity/accuracy.csv (all conditions, with 95 % bootstrap CI over probes)
and extra/identity/per_image_original_to_mooney.csv (how often each Mooney was matched,
for comparing with human ratings later).
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "Original": ROOT / "deliverable/Original",
    "Mooney": ROOT / "deliverable/Mooney",
    "Inverted": ROOT / "extra/images/Inverted",
    "BlurOnly": ROOT / "extra/images/BlurOnly",
    "ThresholdOnly": ROOT / "extra/images/ThresholdOnly",
}
OUT = ROOT / "extra/identity"
R = 20                      # random distractor sets per (probe, target) pair
rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

names = sorted(p.name for p in SETS["Original"].glob("*.png"))
subj = [re.search(r"(yaleB\d+)", n).group(1) for n in names]
by_subj = defaultdict(list)
for i, s in enumerate(subj):
    by_subj[s].append(i)

model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)


def embed(folder: Path) -> np.ndarray:
    xs = []
    for n in names:
        g = cv2.imread(str(folder / n), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (160, 160), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        xs.append(np.repeat(((g - 127.5) / 128.0)[None], 3, 0))  # facenet standardisation, grey -> 3 channels
    with torch.no_grad():
        e = model(torch.tensor(np.stack(xs)).to(dev)).cpu().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


E = {k: embed(v) for k, v in SETS.items()}

# fixed trial list, shared by all conditions (so conditions are directly comparable)
trials = []
for p in range(len(names)):
    others = [i for i in range(len(names)) if subj[i] != subj[p]]
    for t in by_subj[subj[p]]:
        if t == p:
            continue
        for _ in range(R):
            d_subj = rng.choice(sorted({subj[i] for i in others}), 7, replace=False)
            distractors = [rng.choice(by_subj[s]) for s in d_subj]
            trials.append((p, t, distractors))


def run(probe: str, gallery: str):
    per_probe, per_target = defaultdict(list), defaultdict(list)
    for p, t, ds in trials:
        sims = E[gallery][[t, *ds]] @ E[probe][p]
        ok = int(np.argmax(sims) == 0)
        per_probe[p].append(ok)
        per_target[t].append(ok)
    acc_p = np.array([np.mean(v) for v in per_probe.values()])
    boots = [rng.choice(acc_p, len(acc_p)).mean() for _ in range(2000)]
    PER_PROBE[(probe, gallery)] = acc_p
    return acc_p.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), per_target


PER_PROBE = {}
OUT.mkdir(parents=True, exist_ok=True)
rows = []
conds = [("Original", g) for g in SETS] + [("Mooney", "Mooney"), ("Mooney", "Original")]
for probe, gallery in conds:
    acc, lo, hi, per_target = run(probe, gallery)
    rows.append({"probe": probe, "gallery": gallery, "accuracy": round(acc, 3),
                 "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "chance": 0.125})
    print(f"{probe:>8} -> {gallery:<13} acc {acc:.3f}  [{lo:.3f}, {hi:.3f}]")
    if (probe, gallery) == ("Original", "Mooney"):
        with open(OUT / "per_image_original_to_mooney.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "model_correct_rate"])
            for t in sorted(per_target):
                w.writerow([names[t], round(float(np.mean(per_target[t])), 3)])

with open(OUT / "accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("trials per condition:", len(trials))

# paired comparisons (same probes, same trials): bootstrap the per-probe difference
comparisons = [(("Original", "Original"), ("Original", "BlurOnly"), "effect of blur alone"),
               (("Original", "Original"), ("Original", "ThresholdOnly"), "effect of threshold alone"),
               (("Original", "ThresholdOnly"), ("Original", "Mooney"), "adding blur before threshold"),
               (("Original", "Mooney"), ("Original", "Inverted"), "polarity inversion")]
lines = []
for a, b, label in comparisons:
    d = PER_PROBE[a] - PER_PROBE[b]
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lines.append(f"{label:32s} {a[1]} - {b[1]}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                 + ("(CI excludes 0)" if lo > 0 or hi < 0 else "(CI includes 0)"))
m = PER_PROBE[("Original", "Mooney")] - 0.125
boots = [rng.choice(m, len(m)).mean() for _ in range(5000)]
lines.append(f"Original->Mooney above chance by {m.mean():+.3f}  95% CI [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]")
inv = PER_PROBE[("Original", "Inverted")] - 0.125
boots = [rng.choice(inv, len(inv)).mean() for _ in range(5000)]
lines.append(f"Original->Inverted above chance by {inv.mean():+.3f}  95% CI [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]")
(OUT / "paired_tests.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
