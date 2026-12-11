"""
Idea: an invariance network (FaceNet, trained on normal photos, unchanged) plus ONE extra step it
"knows": contrast matching. It is NOT told the probe is a Mooney.

Step: measure the probe's brightness distribution (its "contrast line") and give every album photo
the same distribution (histogram matching), then compare FaceNet codes as before.
  - Mooney probe (only black + white) -> album photos become black/white too (the contrast line
    turns into a step), with the same amount of white.
  - normal probe -> album photos change only a little.

8AFC as before (right person + 7 others). Albums:
  single        1 side-lit photo per person
  front-max     16 photos with near-frontal light, best match counts
  varied-max    16 photos with any light (not near-black), best match counts  (= light search)
Reference (the model IS told the recipe): album made into real Mooneys (blur 3 + 45 % white).

Output: extra/contrast_match/accuracy.csv and summary.txt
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
OUT = ROOT / "extra/contrast_match"
BLUR, WHITE, K = 3.0, 45.0, 16
rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
imgs, subj, az_l, el_l = [], [], [], []
for r in pq.read_table(ROOT / "data/raw/yaleb.parquet").to_pylist():
    m = pat.search(r["image"]["path"])
    if not m:
        continue
    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        continue
    imgs.append(g)
    subj.append(m.group(1))
    az_l.append(int(m.group(2)))
    el_l.append(int(m.group(3)))
az, el, subj_arr = np.array(az_l), np.array(el_l), np.array(subj)
people = sorted(set(subj))
probes = [i for i in range(len(imgs))
          if 25 <= abs(az[i]) <= 85 and -20 <= el[i] <= 45 and imgs[i].mean() >= 35]
pools = {"single": defaultdict(list), "front": defaultdict(list), "varied": defaultdict(list)}
for i, s in enumerate(subj):
    if abs(az[i]) <= 20 and abs(el[i]) <= 20:
        pools["front"][s].append(i)
    if imgs[i].mean() >= 35:
        pools["varied"][s].append(i)
for i in probes:
    pools["single"][subj[i]].append(i)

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


def signature(g):
    """the probe's brightness distribution = 257 percentiles (this IS its contrast line)."""
    return np.percentile(g, Q)


def match(g, sig):
    """give photo g the same brightness distribution as the probe (histogram matching)."""
    ranks = (np.argsort(np.argsort(g.ravel(), kind="stable"), kind="stable") + 0.5) / g.size * 100
    return np.interp(ranks, Q, sig).reshape(g.shape).clip(0, 255).astype(np.uint8)


# fixed trials: probe, 8 people, their album photos for each album kind
def make_trials(probe_list, reps):
    T = []
    for p in probe_list:
        for _ in range(reps):
            cand = [subj[p], *rng.choice([s for s in people if s != subj[p]], 7, replace=False)]
            alb = {}
            for kind in pools:
                alb[kind] = []
                for s in cand:
                    pool = [i for i in pools[kind][s] if i != p]
                    n = 1 if kind == "single" else min(K, len(pool))
                    alb[kind].append([int(x) for x in rng.choice(pool, n, replace=False)])
            T.append((p, alb))
    return T


E_plain = embed(imgs)
moon_probe = {p: make_mooney(imgs[p], BLUR, WHITE, None) for p in probes}
E_moon_probe = dict(zip(probes, embed([moon_probe[p] for p in probes])))
E_mooney_album = embed([make_mooney(g, BLUR, WHITE, None) for g in imgs])  # reference: recipe known


def run(probe_kind, probe_list, reps):
    trials = make_trials(probe_list, reps)
    # contrast-matched album codes: cache by the probe's (rounded) contrast line
    cache = {}
    need = defaultdict(set)
    keys = {}
    for p, alb in trials:
        pimg = moon_probe[p] if probe_kind == "Mooney" else imgs[p]
        sig = signature(pimg)
        key = tuple(np.round(sig / 4).astype(int))
        keys[p] = (key, sig)
        for kind in pools:
            for a in alb[kind]:
                need[key].update(a)
    for key, idx in need.items():
        sig = next(s for k, s in keys.values() if k == key)
        idx = sorted(idx)
        codes = embed([match(imgs[i], sig) for i in idx])
        cache[key] = dict(zip(idx, codes))
    print(f"{probe_kind}: {len(need)} different contrast lines among {len(probe_list)} probes", flush=True)

    conds = [("single, no step", "single", "plain"), ("single + contrast step", "single", "match"),
             ("front-max + contrast step", "front", "match"), ("varied-max, no step", "varied", "plain"),
             ("varied-max + contrast step", "varied", "match"),
             ("REF single, told 'Mooney'", "single", "mooney"), ("REF varied-max, told 'Mooney'", "varied", "mooney")]
    acc = {c[0]: defaultdict(list) for c in conds}
    for p, alb in trials:
        code = E_moon_probe[p] if probe_kind == "Mooney" else E_plain[p]
        key = keys[p][0]
        for name, kind, how in conds:
            sc = []
            for a in alb[kind]:
                if how == "plain":
                    A = E_plain[a]
                elif how == "mooney":
                    A = E_mooney_album[a]
                else:
                    A = np.stack([cache[key][i] for i in a])
                sc.append((A @ code).max())
            acc[name][p].append(int(np.argmax(sc) == 0))
    res = {}
    for name, *_ in conds:
        a = np.array([np.mean(acc[name][p]) for p in probe_list])
        res[name] = a
    return res


rows, per = [], {}
sub = list(rng.choice(probes, 200, replace=False))  # normal probes: smaller check that the step does no harm
for probe_kind, plist, reps in (("Mooney", probes, 5), ("Original", sub, 3)):
    res = run(probe_kind, plist, reps)
    for name, a in res.items():
        boots = [rng.choice(a, len(a)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"probe": probe_kind, "album": name, "accuracy": round(a.mean(), 3),
                     "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "n_probes": len(a), "chance": 0.125})
        print(f"{probe_kind:8s} {name:32s} {a.mean():.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)
        per[(probe_kind, name)] = (a, np.array([subj[p] for p in plist]))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
lines = []
for pk in ("Mooney", "Original"):
    for a, b in [("single + contrast step", "single, no step"),
                 ("varied-max + contrast step", "single + contrast step"),
                 ("varied-max + contrast step", "front-max + contrast step"),
                 ("REF single, told 'Mooney'", "single + contrast step")]:
        (x, ps), (y, _) = per[(pk, a)], per[(pk, b)]
        d = x - y
        pp = np.array([d[ps == s].mean() for s in sorted(set(ps))])
        boots = [rng.choice(pp, len(pp)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"{pk:8s} {a} - {b}: {d.mean():+.3f}  person-level 95% CI [{lo:+.3f}, {hi:+.3f}]"
                     + ("  (excludes 0)" if lo > 0 or hi < 0 else "  (includes 0)"))
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
