import numpy as np

from app.engine import SwapOptions, SwapError, add_watermark, probe_video, _sharpen_region
import pytest


def test_watermark_changes_corner_only():
    img = np.full((360, 640, 3), 200, np.uint8)
    out = add_watermark(img)
    assert out.shape == img.shape
    assert (out[-30:, -60:] != 200).any()
    assert (out[:100, :100] == 200).all()


def test_sharpen_region_keeps_shape():
    img = np.random.randint(0, 255, (100, 100, 3), np.uint8)
    assert _sharpen_region(img, [10, 10, 60, 60]).shape == img.shape


def test_options_validate():
    with pytest.raises(SwapError):
        SwapOptions(mode="x").validate()


def test_probe(media):
    info = probe_video(media[0])
    assert info["width"] == 160 and info["has_audio"] and 0.5 < info["duration"] < 1.5
