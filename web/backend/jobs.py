import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from blendtrace.runtime import configure_runtime, write_json


logger = logging.getLogger(__name__)
JOB_ID = re.compile(r"[a-f0-9]{32}")


class DetectionJobs:
    def __init__(self, root, weights, device, retina_device="auto"):
        self.root = root
        self.weights = weights
        self.device = device
        self.retina_device = retina_device
        self.scorer = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sbi")

    def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for status_file in self.root.glob("*/job.json"):
            if JOB_ID.fullmatch(status_file.parent.name):
                job = self.read(status_file.parent.name)
                if job and job["status"] in ("queued", "running"):
                    job.update(status="failed", error="本地服务已重启，请重新提交视频。")
                    write_json(status_file, job)

    def read(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            return None
        try:
            return json.loads((self.root / job_id / "job.json").read_text())
        except FileNotFoundError:
            return None

    def enqueue(self, job_id, filename, sample=None):
        status_file = self.root / job_id / "job.json"
        job = {"id": job_id, "filename": filename, "status": "queued", "stage": "queued",
               "processed_frames": 0, "target_frames": 32, "checkpoint": self.weights.name}
        if sample:
            job["sample"] = sample
        write_json(status_file, job)
        self.executor.submit(self._run, status_file, dict(job))
        return job

    def _run(self, status_file, job):
        def publish(**updates):
            job.update(updates)
            write_json(status_file, job)

        def progress(count, stage="scoring"):
            publish(stage=stage, processed_frames=count)

        publish(status="running", stage="loading")
        directory = status_file.parent
        try:
            scorer = self._get_scorer()
            from blendtrace.analysis import analyze_video

            report = analyze_video(scorer, directory / "source.mp4", directory / "evidence",
                                   n_frames=job["target_frames"], progress=progress)
            report.pop("video", None)
            if report["status"] == "no_face":
                report["score"] = None
            publish(status="completed", stage="done", result=report, device=str(scorer.device),
                    retina_device=scorer.retina_device)
        except (ValueError, OSError) as error:
            logger.exception("Unable to analyze job %s", job["id"])
            publish(status="failed", error=f"无法读取或分析视频。{type(error).__name__}")
        except Exception:
            logger.exception("SBI job %s failed", job["id"])
            publish(status="failed", error="检测运行失败，请查看本地服务日志。")

    def _get_scorer(self):
        if self.scorer is None:
            configure_runtime()
            import torch
            from blendtrace.inference import Scorer
            from blendtrace.runtime import device_for

            device = device_for(self.device)
            retina = str(device_for(self.retina_device))
            if "cpu" in (device.type, retina):
                torch.set_num_threads(min(4, torch.get_num_threads()))
            self.scorer = Scorer(self.weights, device.type, retina_device=retina)
        return self.scorer

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
