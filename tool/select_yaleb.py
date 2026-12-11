"""Extract Extended Yale B (cropped) and select 100 side-lit faces for the Mooney experiment.

Selection rule: light azimuth 25..85 deg (left or right), elevation -20..+45 deg,
image not too dark; spread over all 38 subjects, alternating light side.
"""
import re, random, io
from pathlib import Path
import numpy as np, cv2, pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
t = pq.read_table(root / "data/raw/yaleb.parquet").to_pylist()
pat = re.compile(r"(yaleB\d+)_P00A([+-]\d+)E([+-]\d+)")
cands = {}
for r in t:
    m = pat.search(r["image"]["path"])
    if not m: continue
    subj, az, el = m.group(1), int(m.group(2)), int(m.group(3))
    if not (25 <= abs(az) <= 85 and -20 <= el <= 45): continue
    img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.mean() < 35: continue  # too dark -> useless
    cands.setdefault(subj, []).append((az, el, img))

random.seed(0)
subjects = sorted(cands)
out = root / "deliverable/Original"; out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*.png"): f.unlink()
chosen, k = [], 0
pools = {s: sorted(cands[s], key=lambda x: random.random()) for s in subjects}
while len(chosen) < 100:
    s = subjects[k % len(subjects)]
    want_left = (k % 2 == 0) != ((k // len(subjects)) % 2 == 1)
    pool = pools[s]
    pick = next((c for c in pool if (c[0] < 0) == want_left), pool[0] if pool else None)
    if pick:
        pool.remove(pick); chosen.append((s, *pick))
    k += 1
for i, (s, az, el, img) in enumerate(chosen, 1):
    cv2.imwrite(str(out / f"{i:03d}_{s}_A{az:+04d}_E{el:+03d}.png"), img)
print(len(chosen), "images ->", out, "| subjects:", len({c[0] for c in chosen}),
      "| left:", sum(c[1] < 0 for c in chosen), "right:", sum(c[1] > 0 for c in chosen))
