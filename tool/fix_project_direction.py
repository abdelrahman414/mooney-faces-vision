"""
Our two extra steps in the PROJECT's own 8AFC direction (as in identity_large.py):
probe = a normal side-lit photo of a person, gallery = 8 Mooneys (the right person's other photo + 7 others).

  old            FaceNet(probe photo) vs FaceNet(each Mooney)
  + contrast     the probe photo gets the contrast of each Mooney (histogram matching), then compare
  + both         the probe person's 16 photos under different lights each get the Mooney's contrast;
                 the best of the 16 counts (light search)

Also saves one real trial (old wrong, new right) for the explainer figure.
Output: extra/fix_project_direction/accuracy.csv, example.npz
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
OUT = ROOT / "extra/fix_project_direction"
BLUR, WHITE, K, R = 3.0, 45.0, 16, 3
rng = np.random.default_rng(1)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
imgs, subj, az, el = [], [], [], []
for r in pq.read_table(ROOT / "data/raw/yaleb.parquet").to_pylist():
    m = pat.search(r["image"]["path"])
    if not m:
        continue
    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        continue
    imgs.append(g); subj.append(m.group(1)); az.append(int(m.group(2))); el.append(int(m.group(3)))
az, el = np.array(az), np.array(el)
people = sorted(set(subj))
side = [i for i in range(len(imgs)) if 25 <= abs(az[i]) <= 85 and -20 <= el[i] <= 45 and imgs[i].mean() >= 35]
by_side, by_any = defaultdict(list), defaultdict(list)
for i in side:
    by_side[subj[i]].append(i)
for i in range(len(imgs)):
    if imgs[i].mean() >= 35:
        by_any[subj[i]].append(i)

model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)


def embed(images):
    out = []
    for k in range(0, len(images), 256):
        xs = [np.repeat(((cv2.resize(g, (160, 160), interpolation=cv2.INTER_CUBIC).astype(np.float32) - 127.5) / 128)[None], 3, 0)
              for g in images[k:k + 256]]
        with torch.no_grad():
            out.append(model(torch.tensor(np.stack(xs)).to(dev)).cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


Q = np.linspace(0, 100, 257)


def match(g, ref):
    sig = np.percentile(ref, Q)
    ranks = (np.argsort(np.argsort(g.ravel(), kind="stable"), kind="stable") + 0.5) / g.size * 100
    return np.interp(ranks, Q, sig).reshape(g.shape).clip(0, 255).astype(np.uint8)


moon = {i: make_mooney(imgs[i], BLUR, WHITE, None) for i in side}
E_moon = dict(zip(side, embed([moon[i] for i in side])))
E_plain = embed(imgs)
# all Mooneys made with the same rule have the same contrast (45 % white), so one matched copy per photo is enough
ref = moon[side[0]]
E_matched = embed([match(g, ref) for g in imgs])

probes = list(rng.choice(side, 300, replace=False))
acc = {k: defaultdict(list) for k in ("old", "contrast", "both", "both+cohort")}
NC = 10  # "background" people, not in this trial
example = None
for p in probes:
    s = subj[p]
    targets = [t for t in by_side[s] if t != p]
    for _ in range(R):
        t = int(rng.choice(targets))
        others = rng.choice([x for x in people if x != s], 7, replace=False)
        gallery = [t] + [int(rng.choice(by_side[o])) for o in others]
        G = np.stack([E_moon[g] for g in gallery])
        old = G @ E_plain[p]
        con = G @ E_matched[p]
        lights = [i for i in by_any[s] if i != t]
        lights = list(rng.choice(lights, min(K, len(lights)), replace=False))
        both_all = G @ E_matched[lights].T          # 8 x 16
        both = both_all.max(1)
        # cohort: how well does each Mooney match the best light of OTHER people (not in this trial)?
        cohort = rng.choice([x for x in people if x != s and x not in others], NC, replace=False)
        bg = np.stack([(G @ E_matched[list(rng.choice(by_any[c], min(K, len(by_any[c])), replace=False))].T).max(1)
                       for c in cohort])          # NC x 8
        norm = (both - bg.mean(0)) / (bg.std(0) + 1e-6)
        for k, sc in (("old", old), ("contrast", con), ("both", both), ("both+cohort", norm)):
            acc[k][p].append(int(np.argmax(sc) == 0))
        if example is None and np.argmax(old) != 0 and np.argmax(both) != 0 and np.argmax(norm) == 0:
            best_light = lights[int(np.argmax(both_all[0]))]
            example = dict(probe=p, gallery=gallery, old=old, both=both, bgm=bg.mean(0), norm=norm, best_light=best_light,
                           best_light_per_item=[lights[int(j)] for j in both_all.argmax(1)])

rows = []
for k in acc:
    a = np.array([np.mean(acc[k][p]) for p in probes])
    boots = [rng.choice(a, len(a)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append({"setup": k, "accuracy": round(a.mean(), 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
                 "n_probes": len(a), "chance": 0.125})
    print(f"{k:9s} {a.mean():.3f} [{lo:.3f}, {hi:.3f}]")
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

subj_p = np.array([subj[p] for p in probes])
for a_, b_ in (("both+cohort", "old"), ("both+cohort", "both")):
    d = np.array([np.mean(acc[a_][p]) - np.mean(acc[b_][p]) for p in probes])
    pp = np.array([d[subj_p == x].mean() for x in sorted(set(subj_p))])
    bt = [rng.choice(pp, len(pp)).mean() for _ in range(5000)]
    lo, hi = np.percentile(bt, [2.5, 97.5])
    line = f"{a_} - {b_}: {d.mean():+.3f}  person-level 95% CI [{lo:+.3f}, {hi:+.3f}]"
    print(line)
    with open(OUT / "summary.txt", "a") as fh:
        fh.write(line + "\n")
if example is None:
    sys.exit()
# save example images
e = example
cv2.imwrite(str(OUT / "ex_probe.png"), imgs[e["probe"]])
for j, g in enumerate(e["gallery"]):
    cv2.imwrite(str(OUT / f"ex_g{j}.png"), moon[g])
    cv2.imwrite(str(OUT / f"ex_light{j}.png"), match(imgs[e["best_light_per_item"][j]], moon[g]))
np.savez(OUT / "example.npz", old=e["old"], both=e["both"], bgm=e["bgm"], norm=e["norm"],
         probe_name=subj[e["probe"]], gallery_names=np.array([subj[g] for g in e["gallery"]]))
print("example probe", subj[e["probe"]], "old", np.round(e["old"], 2), "both", np.round(e["both"], 2))
