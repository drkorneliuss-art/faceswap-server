"""FastAPI-сервер: веб-интерфейс + REST API для замены лица в видео."""
from __future__ import annotations

import hmac
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, config
from .engine import SwapError, SwapOptions, models_present, probe_video
from .jobs import JobManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("faceswap.api")
STATIC = Path(__file__).parent / "static"

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def create_app(manager: Optional[JobManager] = None) -> FastAPI:
    mgr = manager or JobManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mgr.start()
        yield
        mgr.stop()

    app = FastAPI(title="faceswap-server", version=__version__, lifespan=lifespan)
    app.state.jobs = mgr

    def auth(authorization: Optional[str] = Header(None), x_api_token: Optional[str] = Header(None)):
        if not config.API_TOKEN:
            return
        token = x_api_token or ""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:]
        if not hmac.compare_digest(token.strip(), config.API_TOKEN):
            raise HTTPException(401, "Нужен API-токен (заголовок Authorization: Bearer … или X-API-Token)")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/health")
    def health():
        try:
            from .engine import pick_providers
            providers = pick_providers()
        except Exception:  # onnxruntime не установлен (например, в тестах)
            providers = []
        return {
            "ok": True,
            "version": __version__,
            "models_present": models_present(),
            "providers": providers,
            "auth_required": bool(config.API_TOKEN),
            "limits": {
                "max_upload_mb": config.MAX_UPLOAD_MB,
                "max_face_mb": config.MAX_FACE_MB,
                "max_duration_s": config.MAX_DURATION_S,
                "job_ttl_s": config.JOB_TTL_S,
            },
        }

    @app.post("/api/swap", dependencies=[Depends(auth)], status_code=202)
    async def swap(
        video: UploadFile = File(..., description="Видео, где менять лицо"),
        face: UploadFile = File(..., description="Фото нового лица"),
        consent: bool = Form(False, description="Подтверждение согласия людей в видео и на фото"),
        mode: str = Form("all", description="all — все лица, largest — только самое крупное"),
        sharpen: bool = Form(False),
        watermark: bool = Form(True),
    ):
        if not consent:
            raise HTTPException(400, "Нужно подтвердить согласие людей в видео и на фото (consent=true)")
        try:
            opts = SwapOptions(mode=mode, sharpen=sharpen, watermark=watermark).validate()
        except SwapError as e:
            raise HTTPException(400, str(e))
        _check_ext(video.filename, VIDEO_EXT, "видео")
        _check_ext(face.filename, IMAGE_EXT, "фото")
        if mgr.queued_count() >= mgr.max_queue:
            raise HTTPException(429, "Очередь заполнена, попробуйте позже")

        jid, d = mgr.new_job_dir()
        try:
            await _save(video, d / "input_video", config.MAX_UPLOAD_MB)
            await _save(face, d / "input_face", config.MAX_FACE_MB)
            try:
                info = probe_video(d / "input_video")
            except SwapError as e:
                raise HTTPException(400, str(e))
            if info["duration"] > config.MAX_DURATION_S:
                raise HTTPException(413, f"Видео длиннее {config.MAX_DURATION_S} с")
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        job = mgr.submit(jid, d, opts)
        return job.public(mgr.position(jid))

    @app.get("/api/jobs/{jid}", dependencies=[Depends(auth)])
    def job_status(jid: str):
        job = mgr.get(jid)
        if not job:
            raise HTTPException(404, "Задача не найдена или уже удалена")
        return job.public(mgr.position(jid))

    @app.get("/api/jobs/{jid}/result", dependencies=[Depends(auth)])
    def job_result(jid: str):
        job = mgr.get(jid)
        if not job:
            raise HTTPException(404, "Задача не найдена или уже удалена")
        if job.status != "done" or not job.result.is_file():
            raise HTTPException(409, f"Результат ещё не готов (статус: {job.status})")
        return FileResponse(job.result, media_type="video/mp4", filename=f"faceswap_AI_{jid[:8]}.mp4")

    @app.delete("/api/jobs/{jid}", dependencies=[Depends(auth)])
    def job_delete(jid: str):
        if not mgr.delete(jid):
            raise HTTPException(404, "Задача не найдена")
        return {"deleted": jid}

    return app


def _check_ext(name: Optional[str], allowed: set, what: str):
    ext = Path(name or "").suffix.lower()
    if ext and ext not in allowed:
        raise HTTPException(415, f"Неподдерживаемый формат {what}: {ext}")


async def _save(up: UploadFile, dest: Path, limit_mb: int):
    limit = limit_mb * 1024 * 1024
    size = 0
    with dest.open("wb") as f:
        while chunk := await up.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"Файл больше {limit_mb} МБ")
            f.write(chunk)
    if size == 0:
        raise HTTPException(400, "Пустой файл")


app = create_app()
