"""
Experiment 4: a small HUMAN version of the Paper 1 experiment (8AFC, original probe -> Mooney gallery),
plus the polarity question from project slide 8 (Mooney vs inverted Mooney).

Builds extra/human_experiment/experiment.html — one self-contained file (images embedded), works offline
in any browser. Each participant does 2 practice trials (normal photos) + 24 test trials:
12 with normal Mooney galleries and 12 with inverted Mooney galleries. Two counterbalanced versions
(A/B) swap which trial sets are inverted, so the same trial is seen normal by some people and inverted
by others. The page records only: version, trial id, choice, correct, response time. No names.
At the end the participant downloads a small JSON file and sends it to the team.

Also scores FaceNet on exactly the same trials -> extra/human_experiment/model_on_trials.csv
"""
import base64
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extra/human_experiment"
OUT.mkdir(parents=True, exist_ok=True)
DIRS = {"orig": ROOT / "deliverable/Original", "mooney": ROOT / "deliverable/Mooney",
        "inv": ROOT / "extra/images/Inverted"}
rng = np.random.default_rng(42)

names = sorted(p.name for p in DIRS["orig"].glob("*.png"))
subj = [re.search(r"(yaleB\d+)", n).group(1) for n in names]
by_subj = defaultdict(list)
for i, s in enumerate(subj):
    by_subj[s].append(i)

# ---- 24 test trials with 24 different probe people, + 2 practice trials
people = rng.permutation(sorted(by_subj))
trials = []
for s in people[:26]:
    p, t = rng.choice(by_subj[s], 2, replace=False)
    d_subj = rng.choice([x for x in by_subj if x != s], 7, replace=False)
    gallery = [int(t)] + [int(rng.choice(by_subj[x])) for x in d_subj]
    order = rng.permutation(8)
    trials.append({"probe": int(p), "gallery": [gallery[k] for k in order], "answer": int(np.where(order == 0)[0][0])})
practice, test = trials[:2], trials[2:]
for k, tr in enumerate(test):
    tr["id"] = k
    tr["set"] = "S1" if k < 12 else "S2"     # version A: S1 normal, S2 inverted; version B: the opposite

# ---- embed images (only the ones used)
used = sorted({i for tr in trials for i in [tr["probe"], *tr["gallery"]]})


def b64(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


imgs = {kind: {i: b64(DIRS[kind] / names[i]) for i in used} for kind in DIRS}

# ---- FaceNet on the same trials (argmax + softmax probability, as in Paper 1 with beta = 2... on cosine sim)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)


def embed(kind):
    xs = [np.repeat(((cv2.resize(cv2.imread(str(DIRS[kind] / names[i]), 0), (160, 160)).astype(np.float32) - 127.5) / 128)[None], 3, 0)
          for i in range(len(names))]
    with torch.no_grad():
        e = model(torch.tensor(np.stack(xs)).to(dev)).cpu().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


E = {k: embed(k) for k in DIRS}
lines = ["trial_id,gallery_type,model_correct,model_p_correct_softmax"]
for tr in test:
    for g in ("mooney", "inv"):
        sims = E[g][tr["gallery"]] @ E["orig"][tr["probe"]]
        pr = np.exp(2 * sims) / np.exp(2 * sims).sum()   # softmax with inverse temperature 2 (Paper 1, Table 1)
        lines.append(f"{tr['id']},{'Mooney' if g == 'mooney' else 'Inverted'},{int(sims.argmax() == tr['answer'])},{pr[tr['answer']]:.4f}")
(OUT / "model_on_trials.csv").write_text("\n".join(lines) + "\n")
(OUT / "trials.json").write_text(json.dumps({"names": names, "practice": practice, "test": test}, indent=1))

# ---- the page
page = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Face Matching Study</title>
<style>
:root{--bg:#f7f8fa;--card:#fff;--ink:#1d2433;--muted:#5b6475;--accent:#0e7490;--line:#d7dde8;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--ink:#e6e9ef;--muted:#9aa3b2;--accent:#22d3ee;--line:#2c3340;--ok:#4ade80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:760px;margin:0 auto;padding:20px 16px 40px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}
h1{font-size:22px;margin:0 0 8px}p{margin:8px 0}.muted{color:var(--muted);font-size:14px}
button{font:inherit;border:0;border-radius:8px;padding:10px 18px;background:var(--accent);color:#fff;cursor:pointer}
button:disabled{opacity:.4;cursor:default}
.probe{display:flex;flex-direction:column;align-items:center;margin:4px 0 14px}
.probe img{width:130px;border-radius:6px;border:3px solid var(--accent)}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.grid img{width:100%;border-radius:6px;border:3px solid transparent;cursor:pointer;background:#000}
.grid img.locked{cursor:wait;opacity:.85}.grid img:hover:not(.locked){border-color:var(--line)}
.bar{height:6px;background:var(--line);border-radius:3px;margin:10px 0 16px}.bar>div{height:100%;background:var(--accent);border-radius:3px}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
@media (max-width:520px){.grid{grid-template-columns:repeat(2,1fr)}.probe img{width:110px}}
</style></head><body><div class="wrap"><div class="card" id="app"></div></div>
<script>
const DATA = __DATA__;
const app = document.getElementById('app');
const version = Math.random() < 0.5 ? 'A' : 'B';
const pid = Math.random().toString(36).slice(2, 10);
const results = [];
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const kindFor = t => (t.set === 'S1') === (version === 'A') ? 'mooney' : 'inv';
const order = shuffle(DATA.test.slice());
const WAIT_MS = 4000;  // like Paper 1: look at all images for at least 4 s

function intro() {
  app.innerHTML = `<h1>Face matching study</h1>
  <p>This is a short experiment for a university project on visual perception (about 10 minutes).</p>
  <p>On each screen you see <b>one normal photo</b> of a person at the top, and <b>8 black-and-white images</b> below.
  Exactly <b>one</b> of the 8 shows the <b>same person</b>, photographed under different lighting.
  Click the one you think is the same person. If you are not sure, make your best guess.</p>
  <p>Please look at all 8 images: you can click after 4 seconds.</p>
  <p class="muted">We do not collect your name or any personal information. We only record which image you chose and how long it took.
  At the end you download a small file and send it to the student who gave you this link. Participation is voluntary; you can stop at any time.</p>
  <div class="row"><span class="muted">2 practice rounds, then 24 rounds</span><button id="go">Start practice</button></div>`;
  document.getElementById('go').onclick = () => run(DATA.practice.map(t => ({...t, practice: true})), 0, () => {
    app.innerHTML = `<h1>Practice done</h1><p>In the real rounds the 8 images are much harder: they are <b>Mooney images</b>, pure black and white.
    Some look strange. Just try your best.</p><button id="go2">Start</button>`;
    document.getElementById('go2').onclick = () => run(order, 0, finish);
  });
}

function run(list, k, done) {
  if (k >= list.length) return done();
  const t = list[k], kind = t.practice ? 'orig' : kindFor(t);
  const total = list.length;
  app.innerHTML = `<div class="row"><span class="muted">${t.practice ? 'Practice' : 'Round'} ${k + 1} / ${total}</span></div>
    <div class="bar"><div style="width:${100 * k / total}%"></div></div>
    <div class="probe"><img src="${DATA.img.orig[t.probe]}" alt="photo of the person"><span class="muted">Who is this person?</span></div>
    <div class="grid">${t.gallery.map((g, i) => `<img class="locked" data-i="${i}" src="${DATA.img[kind][g]}" alt="option ${i + 1}">`).join('')}</div>`;
  const t0 = performance.now();
  const cells = [...app.querySelectorAll('.grid img')];
  setTimeout(() => cells.forEach(c => c.classList.remove('locked')), WAIT_MS);
  cells.forEach(c => c.onclick = () => {
    if (c.classList.contains('locked')) return;
    const choice = +c.dataset.i;
    if (!t.practice) results.push({trial: t.id, gallery: kind === 'mooney' ? 'Mooney' : 'Inverted', choice, correct: choice === t.answer ? 1 : 0, rt_ms: Math.round(performance.now() - t0)});
    run(list, k + 1, done);
  });
}

function finish() {
  const payload = {participant: pid, version, n: results.length, results};
  const blob = new Blob([JSON.stringify(payload)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  app.innerHTML = `<h1>Thank you!</h1><p>Please download your results file and send it to the student who gave you this link.</p>
    <p><a href="${url}" download="mooney_results_${pid}.json"><button>Download results</button></a></p>
    <p class="muted">The file only contains your choices and response times, plus a random code (${pid}).</p>`;
}
intro();
</script></body></html>"""
data = {"practice": practice, "test": test, "img": {k: {str(i): v for i, v in d.items()} for k, d in imgs.items()}}
html = page.replace("__DATA__", json.dumps(data))
(OUT / "experiment.html").write_text(html)
print("experiment.html", round(len(html) / 1e6, 2), "MB;", len(test), "test trials;", len(used), "images")
m = [l.split(",") for l in lines[1:]]
for g in ("Mooney", "Inverted"):
    sel = [x for x in m if x[1] == g]
    print(f"FaceNet on these trials, {g}: argmax {np.mean([int(x[2]) for x in sel]):.2f}, softmax {np.mean([float(x[3]) for x in sel]):.3f}")
