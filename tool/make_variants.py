"""
Extra experiments: build image variants that isolate the two Mooney steps and test polarity.

    extra/images/Inverted/       Mooney with black and white swapped     (slide 8: contrast polarity)
    extra/images/BlurOnly/       Gaussian blur, NO threshold (still grey) (ablation: is blur the problem?)
    extra/images/ThresholdOnly/  threshold at the same white %, NO blur   (ablation: is binarisation the problem?)

Same parameters as the main Mooneys (blur sigma 3 px, 45 % white, native resolution),
so each variant differs from the Mooney in exactly one step.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from mooney import make_mooney, read_image, to_gray, write_image, list_images  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deliverable/Original"
OUT = ROOT / "extra/images"
BLUR, WHITE = 3.0, 45.0

for f in list_images(SRC):
    img = read_image(f)
    name = f.stem + ".png"
    write_image(OUT / "Inverted" / name, make_mooney(img, BLUR, WHITE, None, invert=True))
    write_image(OUT / "ThresholdOnly" / name, make_mooney(img, 0, WHITE, None))
    g = cv2.GaussianBlur(to_gray(img), (0, 0), sigmaX=BLUR, sigmaY=BLUR)
    write_image(OUT / "BlurOnly" / name, g.clip(0, 255).astype("uint8"))

for d in sorted(OUT.iterdir()):
    print(d.name, len(list(d.glob("*.png"))))
