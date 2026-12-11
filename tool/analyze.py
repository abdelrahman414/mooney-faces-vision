"""
Summarise Part 1 results into data/summary.txt (numbers used in the slides / guide).

Reads the results.csv files written by run_vision.py; re-runs Depth Anything once
to measure whether the black or the white Mooney regions are predicted nearer.
"""
import csv
import statistics as st
from collections import Counter
from math import comb
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "deliverable"


def rd(p):
    return list(csv.DictReader(open(p)))


def fisher_two_sided(a, b, c, d):
    n, r1, c1 = a + b + c + d, a + b, a + c
    p = lambda x: comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)
    p0 = p(a)
    return sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p0 + 1e-12)


out = []
say = lambda *a: out.append(" ".join(str(x) for x in a))

for k in ("Original", "Mooney"):
    f = rd(D / f"Result3/{k}/results.csv")
    v = rd(D / f"Result2/{k}/results.csv")
    s = rd(D / f"Result4/{k}/results.csv")
    say(f"== {k}")
    say("MediaPipe faces detected:", sum(int(x["face_detected"]) for x in f), "/", len(f))
    say("VLM FACE=yes:", sum(x["face"] == "yes" for x in v), "/", len(v))
    say("VLM description mentions a person/face/head:",
        sum(any(w in x["description"].lower() for w in ("face", "person", "head", "man", "woman", "profile")) for x in v))
    say("VLM description says 'silhouette':", sum("silhouette" in x["description"].lower() for x in v))
    say("VLM light answers:", dict(Counter(x["light_pred"] for x in v)), "correct:", sum(int(x["light_correct"]) for x in v))
    say("SAM masks per image: mean", round(st.mean(int(x["n_masks"]) for x in s), 1),
        "| largest mask covers on average", round(st.mean(float(x["largest_mask_pct"]) for x in s), 1), "% of the image")

v = rd(D / "Result2/Mooney/results.csv")
c = Counter((x["light_true"], x["face"]) for x in v)
a, b, cc, dd = c[("right", "yes")], c[("right", "no")], c[("left", "yes")], c[("left", "no")]
say("== VLM Mooney FACE=yes by light side: right", a, "/", a + b, "| left", cc, "/", cc + dd,
    "| Fisher p =", round(fisher_two_sided(a, b, cc, dd), 3))

# depth: are black or white Mooney regions predicted nearer? (Depth Anything outputs relative inverse depth: higher = nearer)
from PIL import Image
from transformers import pipeline
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                device="mps" if __import__("torch").backends.mps.is_available() else "cpu")
white_near = 0
files = sorted((D / "Mooney").glob("*.png"))
for f in files:
    m = cv2.imread(str(f), 0) > 127
    dep = np.array(pipe(Image.open(f).convert("RGB"))["predicted_depth"].squeeze().cpu(), np.float32)
    dep = cv2.resize(dep, (m.shape[1], m.shape[0]))
    white_near += dep[m].mean() > dep[~m].mean()
say("== Depth Anything on Mooney: white region nearer in", white_near, "/", len(files),
    "| black region nearer in", len(files) - white_near)

(ROOT / "data/summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
