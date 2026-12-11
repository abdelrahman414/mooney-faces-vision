"""
Analyse the human experiment: put every participant's downloaded JSON file into
extra/human_experiment/responses/ and run this script.

Reports (like Paper 1):
  - human accuracy for normal vs inverted Mooney galleries (chance = 12.5 %), with a
    participant-level bootstrap CI and the paired polarity difference
  - FaceNet accuracy on exactly the same trials
  - per-trial correlation between human difficulty and the model (Paper 1, Table 1 idea)
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "extra/human_experiment"
files = sorted((H / "responses").glob("*.json"))
if not files:
    raise SystemExit(f"No result files yet. Put participants' .json files in {H / 'responses'}")
rng = np.random.default_rng(0)

people = [json.loads(f.read_text()) for f in files]
people = [p for p in people if p.get("n") == 24]
print(f"{len(people)} complete participants (versions: "
      f"A={sum(p['version'] == 'A' for p in people)}, B={sum(p['version'] == 'B' for p in people)})")

acc = {g: np.array([np.mean([r["correct"] for r in p["results"] if r["gallery"] == g]) for p in people])
       for g in ("Mooney", "Inverted")}
for g, a in acc.items():
    boots = [rng.choice(a, len(a)).mean() for _ in range(5000)]
    print(f"Humans, {g:8s}: {a.mean():.3f}  95% CI [{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]  (chance 0.125)")
d = acc["Mooney"] - acc["Inverted"]
boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
print(f"Humans, polarity effect (Mooney - Inverted): {d.mean():+.3f}  95% CI "
      f"[{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]  | people better on normal: {(d > 0).sum()}/{len(d)}")

model = defaultdict(dict)
for row in csv.DictReader(open(H / "model_on_trials.csv")):
    model[row["gallery_type"]][int(row["trial_id"])] = int(row["model_correct"])
for g in ("Mooney", "Inverted"):
    print(f"FaceNet, {g:8s}: {np.mean(list(model[g].values())):.3f} on the same 24 trials")

# per-trial: fraction of humans correct vs model correct (normal Mooney trials)
per_trial = defaultdict(list)
for p in people:
    for r in p["results"]:
        if r["gallery"] == "Mooney":
            per_trial[r["trial"]].append(r["correct"])
ids = sorted(per_trial)
h = np.array([np.mean(per_trial[i]) for i in ids])
m = np.array([model["Mooney"][i] for i in ids])
if m.std() > 0 and h.std() > 0:
    r = np.corrcoef(h, m)[0, 1]
    print(f"Per-trial correlation human vs FaceNet (Mooney trials): r = {r:+.2f} over {len(ids)} trials "
          f"(each trial seen by about {np.mean([len(per_trial[i]) for i in ids]):.0f} people)")
print("Trials the model got right: humans correct on average", round(h[m == 1].mean(), 3) if (m == 1).any() else "-",
      "| trials the model got wrong:", round(h[m == 0].mean(), 3) if (m == 0).any() else "-")
