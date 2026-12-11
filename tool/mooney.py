"""
Mooney image generator — CompVP Project Part 1.

Pipeline (classic Mooney construction):
    1. load image -> grayscale (luminance)
    2. optional resize to a fixed long side (so blur strength is comparable across images)
    3. Gaussian blur with sigma = `blur` (in pixels at the working resolution)
    4. threshold at the luminance percentile that leaves exactly `white`% of pixels white
    5. optional polarity inversion (contrast reversal experiment)

Usage:
    python mooney.py single  IN.jpg OUT.png --blur 4 --white 45
    python mooney.py batch   IN_DIR OUT_DIR --blur 4 --white 45 [--size 512] [--invert]
    python mooney.py gui     # opens the browser GUI (sliders + live preview + batch tab)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------------- core
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.shape[2] == 4:  # drop alpha
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def resize_long_side(img: np.ndarray, size: int | None) -> np.ndarray:
    if not size:
        return img
    h, w = img.shape[:2]
    s = size / max(h, w)
    if abs(s - 1) < 1e-6:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def make_mooney(img: np.ndarray, blur: float = 4.0, white: float = 50.0,
                size: int | None = 512, invert: bool = False) -> np.ndarray:
    """Return a binary uint8 image (0 / 255).

    blur  : Gaussian sigma in pixels (at working resolution). 0 = no blur.
    white : target percentage of white pixels, 0..100.
    """
    g = to_gray(resize_long_side(img, size))
    if blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigmaX=blur, sigmaY=blur)
    # threshold so that `white`% of pixels end up above it
    t = np.percentile(g, 100.0 - white)
    out = (g > t).astype(np.uint8) * 255
    if invert:
        out = 255 - out
    return out


def mooney_stats(m: np.ndarray) -> dict:
    """Simple quality indicators to help pick the 'good' Mooneys.

    A good Mooney has few, large blobs (not salt-and-pepper fragments) and a
    balanced black/white ratio.
    """
    white_frac = float((m > 0).mean())
    n_w, _, st_w, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    n_b, _, st_b, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), 8)
    area = m.size
    min_area = 0.0005 * area  # blobs smaller than 0.05% of the image = "noise"
    small = int((st_w[1:, cv2.CC_STAT_AREA] < min_area).sum() + (st_b[1:, cv2.CC_STAT_AREA] < min_area).sum())
    blobs = (n_w - 1) + (n_b - 1)
    return {"white_pct": round(100 * white_frac, 2), "blobs": int(blobs), "tiny_blobs": small}


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"cannot encode {path}")
    buf.tofile(str(path))


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))


def batch(in_dir: Path, out_dir: Path, blur: float, white: float, size: int | None,
          invert: bool = False, progress=None) -> list[dict]:
    files = list_images(in_dir)
    rows = []
    for i, f in enumerate(files):
        m = make_mooney(read_image(f), blur, white, size, invert)
        write_image(out_dir / (f.stem + ".png"), m)
        rows.append({"file": f.name, "blur": blur, "white_target": white, **mooney_stats(m)})
        if progress:
            progress((i + 1) / len(files), f.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir.parent / f"{out_dir.name}_stats.csv", "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


# ----------------------------------------------------------------------------- GUI
def run_gui():
    import gradio as gr

    def preview(img, blur, white, size, invert):
        if img is None:
            return None, ""
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        m = make_mooney(bgr, blur, white, int(size) if size else None, invert)
        s = mooney_stats(m)
        return m, f"white: {s['white_pct']}%  ·  blobs: {s['blobs']}  ·  tiny blobs (noise): {s['tiny_blobs']}"

    def run_batch(in_dir, out_dir, blur, white, size, invert, progress=gr.Progress()):
        ind, outd = Path(in_dir).expanduser(), Path(out_dir).expanduser()
        if not ind.is_dir():
            return f"Input folder not found: {ind}"
        rows = batch(ind, outd, blur, white, int(size) if size else None, invert,
                     progress=lambda p, n: progress(p, desc=n))
        return f"Done: {len(rows)} images → {outd}\nStats CSV: {outd.parent / (outd.name + '_stats.csv')}"

    with gr.Blocks(title="Mooney Generator") as app:
        gr.Markdown("# Mooney Image Generator\nGrayscale → Gaussian blur → percentile threshold")
        with gr.Row():
            blur = gr.Slider(0, 30, value=4, step=0.5, label="Blur strength (Gaussian σ, px)")
            white = gr.Slider(5, 95, value=50, step=1, label="White pixels (%)")
            size = gr.Number(value=512, label="Working size (long side, px; 0 = original)")
            invert = gr.Checkbox(value=False, label="Invert polarity")
        with gr.Tab("Single image (live preview)"):
            with gr.Row():
                inp = gr.Image(type="numpy", label="Input")
                out = gr.Image(type="numpy", label="Mooney")
            info = gr.Markdown()
            for c in (inp, blur, white, size, invert):
                c.change(preview, [inp, blur, white, size, invert], [out, info])
        with gr.Tab("Batch (folder)"):
            in_dir = gr.Textbox(label="Input folder", value=str(Path(__file__).resolve().parents[1] / "deliverable/Original"))
            out_dir = gr.Textbox(label="Output folder", value=str(Path(__file__).resolve().parents[1] / "deliverable/Mooney"))
            go = gr.Button("Generate all", variant="primary")
            log = gr.Textbox(label="Log")
            go.click(run_batch, [in_dir, out_dir, blur, white, size, invert], log)
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Mooney image generator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--blur", type=float, default=4.0, help="Gaussian sigma in px (default 4)")
        p.add_argument("--white", type=float, default=50.0, help="percent of white pixels (default 50)")
        p.add_argument("--size", type=int, default=512, help="working long side in px, 0 = keep (default 512)")
        p.add_argument("--invert", action="store_true", help="reverse contrast polarity")

    s = sub.add_parser("single"); s.add_argument("inp", type=Path); s.add_argument("out", type=Path); common(s)
    b = sub.add_parser("batch"); b.add_argument("inp", type=Path); b.add_argument("out", type=Path); common(b)
    sub.add_parser("gui")
    a = ap.parse_args(argv)

    if a.cmd == "gui":
        run_gui()
    elif a.cmd == "single":
        m = make_mooney(read_image(a.inp), a.blur, a.white, a.size or None, a.invert)
        write_image(a.out, m)
        print(a.out, mooney_stats(m))
    else:
        rows = batch(a.inp, a.out, a.blur, a.white, a.size or None, a.invert,
                     progress=lambda p, n: print(f"\r{p:5.0%} {n:40s}", end="", file=sys.stderr))
        print(f"\n{len(rows)} Mooney images written to {a.out}")


if __name__ == "__main__":
    main()
