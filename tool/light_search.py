"""
Extra idea: give an invariance network (FaceNet) a "search over lighting", like IR-IlluminationOnly,
WITHOUT telling it that the probe is a Mooney.

Probe: one side-lit Yale B image, shown either as the Original photo or as its Mooney.
8AFC as before: the right person + 7 other people. Each person in the album is represented by:

  single        1 normal (side-lit) photo                       -> our old test
  front-max     K photos with near-frontal light, keep the BEST match
  varied-mean   K photos with any of the 64 lights, AVERAGE the codes   (still pure invariance)
  varied-max    K photos with any of the 64 lights, keep the BEST match (= "search over light")

front-max vs varied-max has the same number of photos, so a gain there comes from the
different LIGHTS, not from having more photos. varied-mean vs varied-max shows whether
CHOOSING the best light matters. The probe's own image is never in the album.

Output: extra/light_search/accuracy.csv and summary.txt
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
OUT = ROOT / "extra/light_search" / ("all_lights" if __import__("os").environ.get("MIN_MEAN", "0") == "0" else "no_dark")
BLUR, WHITE, R = 3.0, 45.0, 5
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
az, el = np.array(az_l), np.array(el_l)
subj_arr = np.array(subj)
people = sorted(set(subj))

# probes: same side-lit rule as before
probes = [i for i in range(len(imgs))
          if 25 <= abs(az[i]) <= 85 and -20 <= el[i] <= 45 and imgs[i].mean() >= 35]
front = defaultdict(list)
anyl = defaultdict(list)
sidelit = defaultdict(list)
MIN_MEAN = float(__import__("os").environ.get("MIN_MEAN", "0"))  # drop near-black album photos
for i, s in enumerate(subj):
    if imgs[i].mean() >= MIN_MEAN:
        anyl[s].append(i)
    if abs(az[i]) <= 20 and abs(el[i]) <= 20:
        front[s].append(i)
for i in probes:
    sidelit[subj[i]].append(i)
print(f"{len(imgs)} images, {len(people)} people, {len(probes)} probes; "
      f"frontal per person {min(map(len, front.values()))}-{max(map(len, front.values()))}")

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


E_orig = embed(imgs)
E_moon = np.zeros_like(E_orig)
E_moon[probes] = embed([make_mooney(imgs[i], BLUR, WHITE, None) for i in probes])

# fixed trials: (probe, [right person, 7 other people])
trials = []
for p in probes:
    for _ in range(R):
        others = rng.choice([s for s in people if s != subj[p]], 7, replace=False)
        trials.append((p, [subj[p], *others]))


def album(person, kind, k, p):
    """indices of the album photos for one person (never the probe itself)."""
    if kind == "single":
        pool = [i for i in sidelit[person] if i != p]
        return [int(rng.choice(pool))]
    pool = [i for i in (front[person] if kind == "front" else anyl[person]) if i != p]
    return list(rng.choice(pool, min(k, len(pool)), replace=False))


def score(code, idx, how):
    sims = E_orig[idx] @ code
    if how == "max":
        return sims.max()
    m = E_orig[idx].mean(0)
    return float(m @ code / np.linalg.norm(m))


conds = [("single", "single", 1, "max")]
for K in (8, 16):
    conds += [(f"front-max K={K}", "front", K, "max"),
              (f"varied-mean K={K}", "any", K, "mean"),
              (f"varied-max K={K}", "any", K, "max")]

per_probe = {}
rows = []
picked_light = defaultdict(list)  # which light won, for Mooney probes, varied-max K=16
for probe_kind, E_p in (("Original", E_orig), ("Mooney", E_moon)):
    for name, kind, k, how in conds:
        acc = defaultdict(list)
        for p, cand in trials:
            albums = [album(s, kind, k, p) for s in cand]
            sc = [score(E_p[p], a, how) for a in albums]
            acc[p].append(int(np.argmax(sc) == 0))
            if probe_kind == "Mooney" and name == "varied-max K=16":
                a0 = albums[0]
                best = a0[int(np.argmax(E_orig[a0] @ E_p[p]))]
                picked_light[p].append((az[best], el[best]))
        a = np.array([np.mean(acc[p]) for p in probes])
        per_probe[(probe_kind, name)] = a
        boots = [rng.choice(a, len(a)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"probe": probe_kind, "album": name, "accuracy": round(a.mean(), 3),
                     "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "n_probes": len(a), "chance": 0.125})
        print(f"{probe_kind:8s} {name:18s} {a.mean():.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "accuracy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# paired tests, resampling PEOPLE (images of one person are not independent)
probe_subj = subj_arr[probes]
lines = []
for probe_kind in ("Mooney", "Original"):
    for a, b in [("varied-max K=16", "front-max K=16"), ("varied-max K=16", "varied-mean K=16"),
                 ("varied-max K=16", "single"), ("varied-max K=8", "front-max K=8")]:
        d = per_probe[(probe_kind, a)] - per_probe[(probe_kind, b)]
        pp = np.array([d[probe_subj == s].mean() for s in people])
        boots = [rng.choice(pp, len(pp)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"{probe_kind:8s} {a} - {b}: {d.mean():+.3f}  person-level 95% CI [{lo:+.3f}, {hi:+.3f}]"
                     + ("  (excludes 0)" if lo > 0 or hi < 0 else "  (includes 0)"))

# did the search pick a light from the same side as the Mooney's light?
same = [np.mean([np.sign(x) == np.sign(az[p]) for x, _ in v]) for p, v in picked_light.items()]
mean_abs = np.mean([np.mean([abs(x) for x, _ in v]) for v in picked_light.values()])
lines.append(f"Mooney probes, varied-max K=16: winning photo has light from the SAME side as the probe "
             f"in {np.mean(same):.0%} of trials (both sides equally available); mean |azimuth| of winner {mean_abs:.0f} deg")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
