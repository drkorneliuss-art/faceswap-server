"""Движок замены лица: SCRFD (det_10g) + ArcFace (w600k_r50) из buffalo_l и inswapper_128.

Видео читается OpenCV покадрово, кадры сразу кодируются ffmpeg (libx264),
звук берётся из исходного файла в том же проходе ffmpeg.
Никаких сетевых запросов: модели должны лежать в models/ заранее.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import config

log = logging.getLogger("faceswap.engine")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"insightface.*")

ProgressCb = Callable[[int, int], None]


class SwapError(Exception):
    """Ошибка, понятная пользователю (нет лица на фото, битое видео и т.п.)."""


@dataclass
class SwapOptions:
    mode: str = "all"          # all | largest
    sharpen: bool = False      # простое повышение резкости области лица
    watermark: bool = True     # метка «AI» в углу кадра
    max_side: int = config.MAX_SIDE

    def validate(self) -> "SwapOptions":
        if self.mode not in ("all", "largest"):
            raise SwapError("mode должен быть all или largest")
        return self


def pick_providers(device: str = config.DEVICE) -> list[str]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if device != "cpu" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        log.warning("CUDA запрошена, но недоступна в onnxruntime (%s) — работаю на CPU", avail)
    return ["CPUExecutionProvider"]


def model_paths(models_dir: Path = config.MODELS_DIR) -> dict[str, Path]:
    return {
        "det": models_dir / "buffalo_l" / "det_10g.onnx",
        "rec": models_dir / "buffalo_l" / "w600k_r50.onnx",
        "swap": models_dir / "inswapper_128.onnx",
    }


def models_present(models_dir: Path = config.MODELS_DIR) -> bool:
    return all(p.is_file() for p in model_paths(models_dir).values())


class FaceSwapper:
    def __init__(self, models_dir: Path = config.MODELS_DIR, device: str = config.DEVICE):
        from insightface.model_zoo import get_model

        paths = model_paths(models_dir)
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise SwapError(
                "Нет файлов моделей: " + ", ".join(missing) + ". Запустите scripts/download_models.sh"
            )
        self.providers = pick_providers(device)
        ctx = 0 if self.providers[0] == "CUDAExecutionProvider" else -1
        t = time.time()
        self.det = get_model(str(paths["det"]), providers=self.providers)
        self.det.prepare(ctx, input_size=(config.DET_SIZE, config.DET_SIZE), det_thresh=0.5)
        self.rec = get_model(str(paths["rec"]), providers=self.providers)
        self.rec.prepare(ctx)
        self.swapper = get_model(str(paths["swap"]), providers=self.providers)
        self.lock = threading.Lock()
        log.info("Модели загружены за %.1f с, providers=%s", time.time() - t, self.providers)

    # ---------- лица ----------
    def detect(self, img: np.ndarray):
        from insightface.app.common import Face

        bboxes, kpss = self.det.detect(img, max_num=0, metric="default")
        faces = []
        for i in range(bboxes.shape[0]):
            faces.append(Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=float(bboxes[i, 4])))
        return faces

    def source_face(self, image_path: Path):
        img = cv2.imread(str(image_path))
        if img is None:
            raise SwapError("Не удалось прочитать фото лица")
        s = max(img.shape[:2])
        if s > 1600:
            img = cv2.resize(img, None, fx=1600 / s, fy=1600 / s, interpolation=cv2.INTER_AREA)
        faces = self.detect(img)
        if not faces:
            raise SwapError("На фото не найдено лицо — нужен чёткий снимок анфас")
        face = max(faces, key=_area)
        self.rec.get(img, face)
        return face

    def swap_frame(self, frame: np.ndarray, src, opts: SwapOptions) -> tuple[np.ndarray, int]:
        faces = self.detect(frame)
        if opts.mode == "largest" and faces:
            faces = [max(faces, key=_area)]
        out = frame
        for f in faces:
            out = self.swapper.get(out, f, src, paste_back=True)
            if opts.sharpen:
                out = _sharpen_region(out, f.bbox)
        return out, len(faces)

    # ---------- видео ----------
    def swap_video(
        self,
        video_path: Path,
        face_path: Path,
        out_path: Path,
        opts: Optional[SwapOptions] = None,
        progress: Optional[ProgressCb] = None,
    ) -> dict:
        opts = (opts or SwapOptions()).validate()
        with self.lock:  # одна задача на GPU одновременно
            return self._swap_video(video_path, face_path, out_path, opts, progress)

    def _swap_video(self, video_path, face_path, out_path, opts, progress):
        t0 = time.time()
        src = self.source_face(Path(face_path))
        info = probe_video(Path(video_path))
        w, h = info["width"], info["height"]
        scale = min(1.0, opts.max_side / max(w, h))
        ow, oh = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        fps = info["fps"]
        total = info["frames"]

        cap = cv2.VideoCapture(str(video_path))
        cmd = [
            ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", f"{fps:.6f}", "-i", "-",
            "-i", str(video_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-shortest",
            "-movflags", "+faststart",
            "-metadata", "comment=AI-generated (face swap, faceswap-server)",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        n = swapped = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if scale < 1.0:
                    frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                elif frame.shape[1] != ow or frame.shape[0] != oh:
                    frame = frame[:oh, :ow]
                frame, k = self.swap_frame(frame, src, opts)
                swapped += 1 if k else 0
                if opts.watermark:
                    frame = add_watermark(frame)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                n += 1
                if progress:
                    progress(n, max(total, n))
        except BrokenPipeError:
            pass
        finally:
            cap.release()
            try:
                proc.stdin.close()
            except Exception:
                pass
            err = proc.stderr.read().decode(errors="replace")
            rc = proc.wait()
        if rc != 0 or n == 0:
            raise SwapError(f"Ошибка кодирования видео (ffmpeg rc={rc}): {err[-300:]}" if n else "В видео нет кадров")
        return {
            "frames": n,
            "frames_with_faces": swapped,
            "fps": fps,
            "size": [ow, oh],
            "has_audio": info["has_audio"],
            "seconds": round(time.time() - t0, 1),
            "providers": self.providers,
        }


def _area(f) -> float:
    b = f.bbox
    return float((b[2] - b[0]) * (b[3] - b[1]))


def _sharpen_region(img: np.ndarray, bbox) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return img
    roi = img[y1:y2, x1:x2]
    blur = cv2.GaussianBlur(roi, (0, 0), 1.2)
    img = img.copy()
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.5, blur, -0.5, 0)
    return img


def add_watermark(img: np.ndarray, text: str = "AI") -> np.ndarray:
    """Небольшая полупрозрачная метка «AI» в правом нижнем углу."""
    h, w = img.shape[:2]
    scale = max(0.5, min(w, h) / 900)
    th = max(1, int(round(2 * scale)))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    pad = int(8 * scale)
    x2, y2 = w - pad, h - pad
    x1, y1 = x2 - tw - 2 * pad, y2 - tht - base - 2 * pad
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    cv2.putText(img, text, (x1 + pad, y2 - pad - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), th, cv2.LINE_AA)
    return img


def ffmpeg_bin() -> str:
    b = shutil.which("ffmpeg")
    if not b:
        raise SwapError("ffmpeg не найден в PATH")
    return b


def probe_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SwapError("Не удалось открыть видео")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not (1 <= fps <= 240):
        fps = 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise SwapError("Не удалось прочитать размер кадра")
    has_audio = False
    if shutil.which("ffprobe"):
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        has_audio = bool(r.stdout.strip())
    return {"fps": float(fps), "frames": frames, "width": w, "height": h,
            "duration": frames / fps if fps else 0.0, "has_audio": has_audio}
