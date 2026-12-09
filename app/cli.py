"""CLI: python -m app.cli --video in.mp4 --face face.jpg --out out.mp4"""
import argparse
import sys
import time
from pathlib import Path

from .engine import FaceSwapper, SwapError, SwapOptions


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Замена лица в видео (InsightFace inswapper_128), локально")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--face", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["all", "largest"], default="all")
    p.add_argument("--sharpen", action="store_true", help="лёгкое повышение резкости лица")
    p.add_argument("--no-watermark", action="store_true", help="убрать метку «AI» (не рекомендуется)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--max-side", type=int, default=1920)
    a = p.parse_args(argv)

    try:
        t = time.time()
        sw = FaceSwapper(device=a.device)
        print(f"Модели загружены за {time.time() - t:.1f} с, providers={sw.providers}")
        last = [0.0]

        def prog(done, total):
            if time.time() - last[0] > 2 or done == total:
                last[0] = time.time()
                print(f"\rкадр {done}/{total} ({100 * done / max(total, 1):.0f}%)", end="", flush=True)

        opts = SwapOptions(mode=a.mode, sharpen=a.sharpen, watermark=not a.no_watermark, max_side=a.max_side)
        stats = sw.swap_video(a.video, a.face, a.out, opts, prog)
        print()
        print(f"Готово: {a.out}  кадров={stats['frames']} с лицами={stats['frames_with_faces']} "
              f"звук={'да' if stats['has_audio'] else 'нет'} время={stats['seconds']} с "
              f"({stats['frames'] / max(stats['seconds'], 0.01):.2f} кадр/с)")
        return 0
    except SwapError as e:
        print(f"\nОшибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
