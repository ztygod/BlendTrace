import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from vendor.sbi.src.inference.preprocess import crop_face

from .model import load_detector
from .runtime import atomic_write, device_for, write_json


class VideoReadError(RuntimeError):
    pass


def sampled_frames(path, count):
    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or total <= 0:
            raise VideoReadError(f"Cannot decode video or find its length: {path}")
        positions = set(np.linspace(0, total - 1, count, dtype=int))
        fps = capture.get(cv2.CAP_PROP_FPS)
        for index in range(total):
            success, frame = capture.read()
            if not success or frame is None:
                raise VideoReadError(f"Cannot decode {path}, frame {index}/{total}")
            if index in positions:
                yield index, index / fps if fps > 0 else None, frame
    finally:
        capture.release()


class _RetinaMPS(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network.to("mps")

    def forward(self, image):
        # RetinaFace's torchvision NMS and box decoding stay on CPU.
        return tuple(tensor.cpu() for tensor in self.network(image.to("mps")))


@cache
def _retinaface_weights():
    from retinaface.pre_trained_models import models

    model = models["resnet50_2020-07-20"]
    archive = Path(torch.hub.get_dir()) / "checkpoints" / model.url.rsplit("/", 1)[-1]
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(model.url, str(archive), hash_prefix="f168fae3c")
    # Avoid torch.hub's legacy ZIP extraction to a shared, non-atomic .pth file.
    try:
        with ZipFile(archive) as release:
            contents = io.BytesIO(release.read("retinaface_resnet50_2020-07-20.pth"))
    except (BadZipFile, KeyError) as error:
        raise ValueError(f"Invalid RetinaFace archive: {archive}") from error
    return torch.load(contents, map_location="cpu", weights_only=True)


def load_retinaface(device="cpu", *, max_size=2048):
    from retinaface.pre_trained_models import models

    detector = models["resnet50_2020-07-20"].model(max_size=max_size, device="cpu")
    detector.load_state_dict(_retinaface_weights())
    if device_for(device).type == "mps":
        detector.model = _RetinaMPS(detector.model)
    detector.eval()
    return detector


def detected_faces(rgb, face_detector):
    return [face for face in face_detector.predict_jsons(rgb) if len(face["bbox"]) == 4]


def classifier_crop(rgb, box, image_size):
    crop, _, _, _, y0, y1, x0, x1 = crop_face(
        rgb, bbox=np.asarray(box).reshape(2, 2), margin=False, abs_coord=True, phase="test"
    )
    if not crop.size:
        raise ValueError("The face crop is empty")
    return cv2.resize(crop, (image_size, image_size)).transpose(2, 0, 1), (y0, y1, x0, x1)


def face_crops(frame, face_detector, image_size, only_large_faces=True):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = [np.asarray(face["bbox"]).reshape(2, 2) for face in detected_faces(rgb, face_detector)]
    face_areas = [int(np.prod(box[1] - box[0])) for box in boxes]
    largest = max(face_areas, default=0)
    for box, area in zip(boxes, face_areas):
        if area <= 0 or (only_large_faces and area < largest / 2):
            continue
        try:
            crop, _ = classifier_crop(rgb, box, image_size)
        except ValueError:
            continue
        yield crop, box.tolist()


def aggregate_faces(faces):
    by_frame = defaultdict(list)
    for face in faces:
        by_frame[face["frame"]].append(face)
    frames = [max(items, key=lambda face: face["score"]) for items in by_frame.values()]
    frames.sort(key=lambda face: face["frame"])
    return (float(np.mean([frame["score"] for frame in frames])) if frames else 0.5), frames


class Scorer:
    def __init__(self, checkpoint, device="auto", batch_size=8, retina_device="cpu", *, retina_size=2048):
        self.device = device_for(device)
        self.model, self.image_size = load_detector(checkpoint, self.device)
        self.retina_device = str(device_for(retina_device))
        self.face_detector = load_retinaface(self.retina_device, max_size=retina_size)
        self.batch_size = batch_size

    @torch.inference_mode()
    def probabilities(self, crops):
        image = torch.from_numpy(np.stack(crops)).to(self.device, dtype=torch.float32).div_(255)
        return self.model(image).softmax(dim=1)[:, 1].cpu().tolist()

    def image(self, path):
        frame = cv2.imread(str(path))
        if frame is None:
            raise VideoReadError(f"Cannot read image: {path}")
        detected = list(face_crops(frame, self.face_detector, self.image_size, only_large_faces=False))
        if not detected:
            return {"image": str(path), "score": 0.5, "status": "no_face", "faces": []}
        scores = self.probabilities([crop for crop, _ in detected])
        return {"image": str(path), "score": max(scores), "status": "ok",
                "faces": [{"bbox": box, "score": score} for (_, box), score in zip(detected, scores)]}

    def video(self, path, n_frames=32, progress=None):
        crops, entries, faces = [], [], []

        def score_batch():
            for entry, score in zip(entries, self.probabilities(crops)):
                faces.append({**entry, "score": score})
            crops.clear()
            entries.clear()

        sampled = 0
        for frame_id, time_seconds, frame in sampled_frames(path, n_frames):
            sampled += 1
            for crop, bbox in face_crops(frame, self.face_detector, self.image_size):
                crops.append(crop)
                entries.append({"frame": frame_id, "time_seconds": time_seconds, "bbox": bbox})
                if len(crops) == self.batch_size:
                    score_batch()
            if progress is not None:
                progress(sampled)
        if crops:
            score_batch()
        score, frame_scores = aggregate_faces(faces)
        return {"video": str(path), "score": score, "sampled_frames": sampled,
                "valid_frames": len(frame_scores), "scored_faces": len(faces),
                "status": "ok" if faces else "no_face", "frames": frame_scores}


def evaluate(scorer, records, checkpoint, n_frames, output, dataset, full_protocol):
    with checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    signature = hashlib.sha256()
    settings = {
        "checkpoint": checkpoint_hash, "frames": n_frames, "image_size": scorer.image_size,
        "device": str(scorer.device), "retina_device": scorer.retina_device, "torch": str(torch.__version__),
    }
    signature.update(json.dumps(settings, sort_keys=True).encode())
    for video in records:
        source = video.path.stat()
        signature.update(json.dumps([str(video.path.resolve()), video.label, video.method,
                                     source.st_size, source.st_mtime_ns]).encode())
    score_cache = output / ".scores" / signature.hexdigest()
    rows = []
    reused = 0
    for index, video in enumerate(tqdm(records, desc=dataset, unit="video")):
        cached = score_cache / f"{index:06d}.json"
        if cached.is_file():
            rows.append(json.loads(cached.read_text()))
            reused += 1
            continue
        try:
            result = scorer.video(video.path, n_frames)
        except VideoReadError as error:
            result = {"video": str(video.path), "score": 0.5, "status": "read_error", "error": str(error)}
        result.pop("frames", None)
        row = {"label": video.label, "method": video.method, **result}
        if row["status"] != "read_error":
            write_json(cached, row)
        rows.append(row)

    def metrics(items):
        labels = [row["label"] for row in items]
        scores = [row["score"] for row in items]
        return {"real": labels.count(0), "fake": labels.count(1),
                "auc": float(roc_auc_score(labels, scores)),
                "ap": float(average_precision_score(labels, scores))}

    statuses = Counter(row["status"] for row in rows)
    report = {"dataset": dataset, "full_protocol": bool(full_protocol and not statuses["read_error"]),
              "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
              "device": str(scorer.device), "retina_device": scorer.retina_device,
              "n_frames": n_frames, "image_size": scorer.image_size,
              "statuses": dict(statuses), "reused_scores": reused, **metrics(rows)}
    if dataset == "FF":
        real = [row for row in rows if row["label"] == 0]
        report["by_method"] = {}
        for method in sorted({row["method"] for row in rows if row["label"] == 1 and row["method"]}):
            group = real + [row for row in rows if row["label"] == 1 and row["method"] == method]
            report["by_method"][method] = {**metrics(group), "statuses": dict(Counter(row["status"] for row in group))}

    def write_scores(path):
        fields = ("video", "label", "method", "score", "status", "sampled_frames", "valid_frames", "scored_faces", "error")
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    atomic_write(output / "scores.csv", write_scores)
    write_json(output / "metrics.json", report)
    return report
