"""Charts for the PowerPoint / guide -> extra/figures/*.png (light background, readable at slide size)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "extra/figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ORDER = ["Original", "BlurOnly", "ThresholdOnly", "Mooney", "Inverted"]
LABEL = {"Original": "Original", "BlurOnly": "Blur only", "ThresholdOnly": "Threshold only",
         "Mooney": "Mooney", "Inverted": "Inverted\nMooney"}
COL = {"Original": "#64748b", "BlurOnly": "#0e7490", "ThresholdOnly": "#b45309", "Mooney": "#1d2433", "Inverted": "#7c3aed"}


def rd(p):
    return list(csv.DictReader(open(p)))


# 1. identity 8AFC on 825 images
rows = {r["gallery"]: r for r in rd(ROOT / "extra/identity_large/accuracy.csv")}
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(ORDER))
acc = [float(rows[k]["accuracy"]) * 100 for k in ORDER]
lo = [acc[i] - float(rows[k]["ci95_low"]) * 100 for i, k in enumerate(ORDER)]
hi = [float(rows[k]["ci95_high"]) * 100 - acc[i] for i, k in enumerate(ORDER)]
ax.bar(x, acc, color=[COL[k] for k in ORDER], yerr=[lo, hi], capsize=4)
ax.axhline(12.5, ls="--", color="#dc2626", lw=1.5)
ax.text(-0.4, 14.5, "chance (12.5 %)", color="#dc2626", ha="left", fontsize=10)
for i, a in enumerate(acc):
    ax.text(i, a + hi[i] + 2, f"{a:.0f}%", ha="center", fontsize=11)
ax.set_xticks(x, [LABEL[k] for k in ORDER])
ax.set_ylabel("Correct identity (%)")
ax.set_ylim(0, 105)
ax.set_title("FaceNet: find the same person among 8 images\n(probe = original photo; 825 images, 38 people; 95% CI)", fontsize=12)
fig.savefig(FIG / "identity_8afc.png")
plt.close(fig)

# 2. depth similarity
dsum = {}
for line in (ROOT / "extra/depth_similarity_summary.txt").read_text().splitlines():
    k = line.split()[0]
    m = float(line.split("mean r = ")[1].split()[0])
    ci = line.split("[")[1].split("]")[0].split(",")
    dsum[k] = (m, float(ci[0]), float(ci[1]))
keys = ["BlurOnly", "ThresholdOnly", "Mooney", "Inverted"]
fig, ax = plt.subplots(figsize=(8, 4.5))
vals = [dsum[k][0] for k in keys]
ax.bar(range(4), vals, color=[COL[k] for k in keys],
       yerr=[[vals[i] - dsum[k][1] for i, k in enumerate(keys)], [dsum[k][2] - vals[i] for i, k in enumerate(keys)]], capsize=4)
b = dsum["Baseline_other_person"][0]
ax.axhline(b, ls="--", color="#15803d", lw=1.5)
ax.text(3.45, b + 0.03, f"a different person's face: r = {b:.2f}", color="#15803d", ha="right", fontsize=10)
ax.axhline(0, color="#999", lw=0.8)
for i, (v, k) in enumerate(zip(vals, keys)):
    ax.text(i, (dsum[k][2] + 0.03) if v >= 0 else (dsum[k][1] - 0.08), f"{v:+.2f}", ha="center", fontsize=11)
ax.set_xticks(range(4), [LABEL[k] for k in keys])
ax.set_ylabel("Correlation with depth of original (r)")
ax.set_ylim(-0.25, 1.1)
ax.set_title("Depth Anything: is the same 3D shape recovered?\n(100 images; 95% CI)", fontsize=12)
fig.savefig(FIG / "depth_similarity.png")
plt.close(fig)

# 3. sweep heatmap
sw = rd(ROOT / "extra/sweep.csv")
blurs = sorted({float(r["blur"]) for r in sw})
whites = sorted({int(r["white_pct"]) for r in sw})
M = np.full((len(blurs), len(whites)), np.nan)
for r in sw:
    M[blurs.index(float(r["blur"])), whites.index(int(r["white_pct"]))] = float(r["facenet_8afc"]) * 100
fig, ax = plt.subplots(figsize=(9, 4.5))
im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=12.5, vmax=np.nanmax(M))
for i in range(len(blurs)):
    for j in range(len(whites)):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="white" if M[i, j] < 22 else "black", fontsize=10)
ax.set_xticks(range(len(whites)), [f"{w}%" for w in whites])
ax.set_yticks(range(len(blurs)), [f"{b:g}" for b in blurs])
ax.set_xlabel("White pixels")
ax.set_ylabel("Blur σ (px)")
ax.add_patch(plt.Rectangle((whites.index(45) - .5, blurs.index(3) - .5), 1, 1, fill=False, ec="#22d3ee", lw=3))
ax.add_patch(plt.Rectangle((whites.index(16) - .5, -.5), 1, len(blurs), fill=False, ec="#f97316", lw=2, ls="--"))
ax.text(whites.index(16), -0.75, "Paper 1 (16 %)", color="#f97316", ha="center", fontsize=10)
ax.text(whites.index(45), -0.75, "ours", color="#0e7490", ha="center", fontsize=10)
fig.colorbar(im, ax=ax, label="FaceNet identity accuracy (%)  · chance 12.5")
ax.set_title("Which Mooney settings leave identity information for the AI?", fontsize=12, pad=22)
fig.savefig(FIG / "sweep_heatmap.png")
plt.close(fig)

# 4. all four systems across image types (our 100 images)
def count(path, fn):
    rs = rd(path)
    return 100 * sum(fn(r) for r in rs) / len(rs)


src = {"Original": ROOT / "deliverable", "Mooney": ROOT / "deliverable",
       "BlurOnly": ROOT / "extra/results", "ThresholdOnly": ROOT / "extra/results", "Inverted": ROOT / "extra/results"}
res = lambda k, n: (src[k] / f"Result{n}" / k / "results.csv") if src[k] != ROOT / "deliverable" else (ROOT / f"deliverable/Result{n}/{k}/results.csv")
metrics = {
    "MediaPipe: face found": lambda k: count(res(k, 3), lambda r: int(r["face_detected"])),
    "VLM: answers FACE = yes": lambda k: count(res(k, 2), lambda r: r["face"] == "yes"),
    "VLM: describes a person": lambda k: count(res(k, 2), lambda r: any(w in r["description"].lower() for w in ("face", "person", "head", "man", "woman", "profile"))),
}
# SAM is left out on purpose: on BlurOnly it returns almost no confident masks (0.5 per image),
# so "largest segment" is not comparable across image types (see guide, chapter 5b).
fig, ax = plt.subplots(figsize=(10, 4.8))
w = 0.8 / len(ORDER)
for i, k in enumerate(ORDER):
    vals = [f(k) for f in metrics.values()]
    ax.bar(np.arange(len(metrics)) + (i - 2) * w, vals, w, color=COL[k], label=LABEL[k].replace("\n", " "))
ax.set_xticks(range(len(metrics)), list(metrics))
ax.set_ylabel("%")
ax.set_ylim(0, 110)
ax.legend(ncol=5, fontsize=10, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title("Four vision systems on five image types (our 100 images)", fontsize=12, pad=34)
fig.savefig(FIG / "systems_by_variant.png")
plt.close(fig)
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
