import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    video = d / "clip.mp4"
    if not shutil.which("ffmpeg"):
        pytest.skip("нужен ffmpeg")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1", "-pix_fmt", "yuv420p",
                    "-shortest", str(video)], check=True)
    face = d / "face.jpg"
    cv2.imwrite(str(face), np.full((64, 64, 3), 128, np.uint8))
    return video, face


def wait_done(client, jid, headers=None, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{jid}", headers=headers or {}).json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("задача не завершилась")
