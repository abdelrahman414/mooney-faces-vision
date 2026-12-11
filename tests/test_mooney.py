"""Unit tests for the Mooney generator (tool/mooney.py). No dataset or models needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))
import mooney  # noqa: E402


def gradient_face(h=192, w=168, seed=0):
    """A smooth synthetic 'side-lit' image: bright on the right, dark on the left, plus noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, w, dtype=np.float32)
    img = np.tile(x, (h, 1)) + rng.normal(0, 10, (h, w)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_output_is_binary():
    m = mooney.make_mooney(gradient_face())
    assert set(np.unique(m)) <= {0, 255}


@pytest.mark.parametrize("white", [20, 45, 50, 70])
def test_white_percentage_matches_target(white):
    m = mooney.make_mooney(gradient_face(), blur=3, white=white, size=None)
    assert abs(100 * (m > 0).mean() - white) < 1.0


def test_invert_swaps_black_and_white():
    img = gradient_face()
    a = mooney.make_mooney(img, invert=False, size=None)
    b = mooney.make_mooney(img, invert=True, size=None)
    assert np.array_equal(a, 255 - b)


def test_resize_long_side_keeps_aspect_ratio():
    out = mooney.resize_long_side(np.zeros((192, 168), np.uint8), 512)
    assert max(out.shape) == 512
    assert out.shape[0] / out.shape[1] == pytest.approx(192 / 168, rel=0.01)


def test_size_none_keeps_native_resolution():
    assert mooney.make_mooney(gradient_face(), size=None).shape == (192, 168)


def test_color_and_alpha_inputs_become_gray():
    rgba = np.zeros((10, 12, 4), np.uint8)
    assert mooney.to_gray(rgba).shape == (10, 12)


def test_more_blur_gives_fewer_blobs():
    img = gradient_face()
    sharp = mooney.mooney_stats(mooney.make_mooney(img, blur=0, size=None))
    smooth = mooney.mooney_stats(mooney.make_mooney(img, blur=6, size=None))
    assert smooth["blobs"] < sharp["blobs"]


def test_batch_writes_pngs_and_stats(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for i in range(3):
        mooney.write_image(src / f"face{i}.png", gradient_face(seed=i))
    rows = mooney.batch(src, dst, blur=3, white=45, size=None)
    assert len(rows) == 3
    assert sorted(p.name for p in dst.glob("*.png")) == ["face0.png", "face1.png", "face2.png"]
    assert (tmp_path / "out_stats.csv").exists()


def test_unreadable_file_raises(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        mooney.read_image(bad)
