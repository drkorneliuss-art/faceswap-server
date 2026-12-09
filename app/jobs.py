"""Очередь задач: один фоновый поток (одна задача на GPU за раз) + очистка по TTL."""
from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import config
from .engine import SwapError, SwapOptions

log = logging.getLogger("faceswap.jobs")

# process(video, face, out, opts, progress) -> dict
Processor = Callable[..., dict]


@dataclass
class Job:
    id: str
    dir: Path
    opts: SwapOptions
    status: str = "queued"          # queued | processing | done | error
    progress: float = 0.0
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None
    stats: dict = field(default_factory=dict)

    @property
    def video(self) -> Path:
        return self.dir / "input_video"

    @property
    def face(self) -> Path:
        return self.dir / "input_face"

    @property
    def result(self) -> Path:
        return self.dir / "result.mp4"

    def public(self, position: Optional[int] = None) -> dict:
        d = {
            "id": self.id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "error": self.error,
            "created": self.created,
            "finished": self.finished,
            "expires": (self.finished or self.created) + config.JOB_TTL_S,
            "stats": self.stats,
        }
        if position is not None:
            d["queue_position"] = position
        return d


_default_swapper = None
_default_lock = threading.Lock()


def default_processor(video, face, out, opts, progress):
    global _default_swapper
    from .engine import FaceSwapper

    with _default_lock:
        if _default_swapper is None:
            _default_swapper = FaceSwapper()
    return _default_swapper.swap_video(video, face, out, opts, progress)


class JobManager:
    def __init__(self, data_dir: Path = config.DATA_DIR, processor: Processor = default_processor,
                 ttl_s: int = config.JOB_TTL_S, max_queue: int = config.MAX_QUEUE):
        self.data_dir = Path(data_dir) / "jobs"
        self.processor = processor
        self.ttl_s = ttl_s
        self.max_queue = max_queue
        self.jobs: dict[str, Job] = {}
        self.q: "queue.Queue[str]" = queue.Queue()
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---------- жизненный цикл ----------
    def start(self):
        # всё, что осталось от прошлого запуска, удаляем (задачи в памяти не переживают рестарт)
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir, ignore_errors=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for target in (self._worker, self._janitor):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, wipe: bool = True):
        self._stop.set()
        self.q.put("")
        if wipe:  # при остановке сервера не оставляем загрузки и результаты на диске
            shutil.rmtree(self.data_dir, ignore_errors=True)

    # ---------- API ----------
    def new_job_dir(self) -> tuple[str, Path]:
        jid = uuid.uuid4().hex
        d = self.data_dir / jid
        d.mkdir(parents=True, exist_ok=True)
        return jid, d

    def queued_count(self) -> int:
        with self.lock:
            return sum(1 for j in self.jobs.values() if j.status in ("queued", "processing"))

    def submit(self, jid: str, d: Path, opts: SwapOptions) -> Job:
        job = Job(id=jid, dir=d, opts=opts)
        with self.lock:
            self.jobs[jid] = job
        self.q.put(jid)
        log.info("job %s queued", jid)
        return job

    def get(self, jid: str) -> Optional[Job]:
        with self.lock:
            return self.jobs.get(jid)

    def position(self, jid: str) -> Optional[int]:
        with self.lock:
            queued = sorted((j for j in self.jobs.values() if j.status == "queued"), key=lambda j: j.created)
            for i, j in enumerate(queued):
                if j.id == jid:
                    return i + 1
        return None

    def delete(self, jid: str) -> bool:
        with self.lock:
            job = self.jobs.pop(jid, None)
        if job:
            shutil.rmtree(job.dir, ignore_errors=True)
        return job is not None

    # ---------- фоновые потоки ----------
    def _worker(self):
        while not self._stop.is_set():
            jid = self.q.get()
            job = self.get(jid) if jid else None
            if job is None or job.status != "queued":
                continue
            job.status = "processing"
            log.info("job %s processing", jid)

            def progress(done, total, job=job):
                job.progress = min(1.0, done / max(total, 1))

            try:
                job.stats = self.processor(job.video, job.face, job.result, job.opts, progress) or {}
                job.status, job.progress = "done", 1.0
                log.info("job %s done in %ss", jid, job.stats.get("seconds"))
            except SwapError as e:
                job.status, job.error = "error", str(e)
                log.info("job %s failed: %s", jid, e)
            except Exception as e:  # noqa: BLE001
                job.status, job.error = "error", "Внутренняя ошибка обработки"
                log.exception("job %s crashed: %s", jid, type(e).__name__)
            finally:
                job.finished = time.time()
                # исходники больше не нужны — удаляем сразу
                for p in (job.video, job.face):
                    p.unlink(missing_ok=True)

    def cleanup_once(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        expired = []
        with self.lock:
            for j in self.jobs.values():
                if j.status in ("done", "error") and now - (j.finished or j.created) > self.ttl_s:
                    expired.append(j.id)
        for jid in expired:
            self.delete(jid)
        # «сироты» на диске (например, после неудачной загрузки)
        known = set(self.jobs)
        if self.data_dir.exists():
            for d in self.data_dir.iterdir():
                if d.name not in known and now - d.stat().st_mtime > self.ttl_s:
                    shutil.rmtree(d, ignore_errors=True)
        if expired:
            log.info("cleanup: removed %d jobs", len(expired))
        return len(expired)

    def _janitor(self):
        while not self._stop.wait(config.CLEANUP_EVERY_S):
            try:
                self.cleanup_once()
            except Exception:  # noqa: BLE001
                log.exception("cleanup failed")
