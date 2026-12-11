# Same light search, but compare PICTURES (pixel correlation after blur), not FaceNet codes.
import re, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tool"))
from mooney import make_mooney
rng = np.random.default_rng(0)
pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
imgs, subj, az = [], [], []
for r in pq.read_table(ROOT / "data/raw/yaleb.parquet").to_pylist():
    m = pat.search(r["image"]["path"])
    if not m: continue
    g = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None: continue
    imgs.append(g); subj.append(m.group(1)); az.append(int(m.group(2)))
el = None
az = np.array(az); people = sorted(set(subj))
probes = [i for i in range(len(imgs)) if 25 <= abs(az[i]) <= 85 and imgs[i].mean() >= 35]
probes = [i for i in probes]
def vec(g):
    v = cv2.resize(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 3), (42, 48)).ravel()
    v = v - v.mean(); return v / (np.linalg.norm(v) + 1e-6)
V = np.stack([vec(g) for g in imgs])
anyl = defaultdict(list); front = defaultdict(list); side = defaultdict(list)
for i, s in enumerate(subj):
    if imgs[i].mean() >= 35: anyl[s].append(i)
    if abs(az[i]) <= 20: front[s].append(i)
for i in probes: side[subj[i]].append(i)
M = {p: vec(make_mooney(imgs[p], 3.0, 45.0, None)) for p in probes}
res = defaultdict(list); sameside = []
for p in probes:
    for _ in range(5):
        cand = [subj[p], *rng.choice([s for s in people if s != subj[p]], 7, replace=False)]
        for name, pool in (("single", side), ("front-max", front), ("varied-max", anyl)):
            sc = []
            for s in cand:
                idx = [i for i in pool[s] if i != p]
                idx = [int(rng.choice(idx))] if name == "single" else list(rng.choice(idx, min(16, len(idx)), replace=False))
                sims = V[idx] @ M[p]; sc.append(sims.max())
                if name == "varied-max" and s == subj[p]:
                    sameside.append(np.sign(az[idx[int(np.argmax(sims))]]) == np.sign(az[p]))
            res[name].append(int(np.argmax(sc) == 0))
for k, v in res.items(): print(f"PIXEL compare, Mooney probe, {k:11s} {np.mean(v):.3f}")
print(f"PIXEL varied-max: winning light on SAME side as the Mooney: {np.mean(sameside):.0%}")
