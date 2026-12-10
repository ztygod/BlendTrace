import os
import re
import shutil
from contextlib import asynccontextmanager
from uuid import uuid4

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from blendtrace.runtime import ROOT, RUNS, WEIGHTS

from .benchmark import benchmark_status
from .jobs import DetectionJobs


FRONTEND = ROOT / "web/frontend/dist"
MAX_UPLOAD_BYTES = 250 * 1024 * 1024
SAMPLES = {
    "real": ("公开真实样例", "Kim_10s_b.mp4"),
    "fake": ("公开伪造样例", "Kim_10s_a.mp4"),
}
SAMPLES_DIR = ROOT / "examples/public-video-check"


def error(message, status):
    return JSONResponse({"error": message}, status_code=status)


def display_filename(value):
    basename = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return re.sub(r"[\x00-\x1f\x7f]", "", basename)[:200]


def same_origin(request):
    origin = request.headers.get("origin")
    return origin is None or origin == str(request.base_url).rstrip("/")


def create_app(
    job_root=RUNS / "web", benchmark_root=RUNS / "ff-c23-baseline",
    weights=WEIGHTS / "FFc23.tar", device="auto", retina_device="auto",
):
    jobs = DetectionJobs(job_root, weights, device, retina_device)

    @asynccontextmanager
    async def lifespan(_):
        jobs.start()
        try:
            yield
        finally:
            await run_in_threadpool(jobs.close)

    async def metadata(_):
        samples = [{"id": key, "name": label, "filename": filename, "available": (SAMPLES_DIR / filename).is_file()}
                   for key, (label, filename) in SAMPLES.items()]
        return JSONResponse({"max_upload_bytes": MAX_UPLOAD_BYTES, "frames": 32,
                             "checkpoint": weights.name, "ready": weights.is_file(), "samples": samples})

    async def benchmark(_):
        return JSONResponse(await run_in_threadpool(benchmark_status, benchmark_root))

    async def sample_video(request):
        sample = SAMPLES.get(request.path_params["sample_id"])
        if sample is None or not (SAMPLES_DIR / sample[1]).is_file():
            return error("本地样例不存在。", 404)
        return FileResponse(SAMPLES_DIR / sample[1], media_type="video/mp4")

    async def upload(request):
        if not same_origin(request):
            return error("请在本地实验页面上传视频。", 403)
        if not weights.is_file():
            return error("本地 SBI 权重尚未安装。", 503)
        filename = display_filename(request.query_params.get("filename", ""))
        if not filename.lower().endswith(".mp4"):
            return error("请选择 MP4 文件。", 415)
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > MAX_UPLOAD_BYTES:
            return error("视频大小超过 250 MB。", 413)

        job_id = uuid4().hex
        directory = jobs.root / job_id
        directory.mkdir()
        source = directory / "source.mp4"
        keep = False
        try:
            received = 0
            with source.open("wb") as output:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > MAX_UPLOAD_BYTES:
                        return error("视频大小超过 250 MB。", 413)
                    output.write(chunk)
            with source.open("rb") as stream:
                header = stream.read(8)
            if header[4:8] != b"ftyp":
                return error("文件未识别为有效的 MP4。", 415)
            job = jobs.enqueue(job_id, filename)
            keep = True
            return JSONResponse(job, status_code=202)
        except ClientDisconnect:
            return error("上传已断开，请重试。", 400)
        finally:
            if not keep:
                shutil.rmtree(directory)

    async def run_sample(request):
        if not same_origin(request):
            return error("请在本地实验页面运行样例。", 403)
        if not weights.is_file():
            return error("本地 SBI 权重尚未安装。", 503)
        key = request.path_params["sample_id"]
        sample = SAMPLES.get(key)
        if sample is None or not (SAMPLES_DIR / sample[1]).is_file():
            return error("本地样例不存在。", 404)
        job_id = uuid4().hex
        directory = jobs.root / job_id
        directory.mkdir()
        try:
            await run_in_threadpool(shutil.copyfile, SAMPLES_DIR / sample[1], directory / "source.mp4")
            job = jobs.enqueue(job_id, sample[1], sample=key)
        except Exception:
            shutil.rmtree(directory)
            raise
        return JSONResponse(job, status_code=202)

    async def job_status(request):
        job = jobs.read(request.path_params["job_id"])
        return JSONResponse(job) if job else error("找不到检测任务。", 404)

    async def job_video(request):
        job = jobs.read(request.path_params["job_id"])
        if job is None:
            return error("找不到检测任务。", 404)
        return FileResponse(jobs.root / job["id"] / "source.mp4", media_type="video/mp4")

    async def job_evidence(request):
        job = jobs.read(request.path_params["job_id"])
        frame = request.path_params["frame"]
        if job is None or job["status"] != "completed":
            return error("没有可查看的热图。", 404)
        asset = jobs.root / job["id"] / "evidence" / f"frame-{frame}.png"
        return FileResponse(asset, media_type="image/png") if asset.is_file() else error("这一帧没有热图。", 404)

    async def frontend_unavailable(_):
        return PlainTextResponse("前端尚未构建。请运行 bash scripts/run-web.sh。", status_code=503)

    frontend = (Mount("/", app=StaticFiles(directory=FRONTEND, html=True))
                if (FRONTEND / "index.html").is_file() else Route("/", frontend_unavailable))

    return Starlette(
        lifespan=lifespan,
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])],
        routes=[
            Route("/api/meta", metadata),
            Route("/api/benchmark", benchmark),
            Route("/api/samples/{sample_id}/video", sample_video),
            Route("/api/jobs", upload, methods=["POST"]),
            Route("/api/jobs/sample/{sample_id}", run_sample, methods=["POST"]),
            Route("/api/jobs/{job_id}", job_status),
            Route("/api/jobs/{job_id}/video", job_video),
            Route("/api/jobs/{job_id}/heatmap/{frame:int}", job_evidence),
            frontend,
        ],
    )


app = create_app(device=os.environ.get("BLENDTRACE_DEVICE", "auto"),
                 retina_device=os.environ.get("BLENDTRACE_RETINA_DEVICE", "auto"))
