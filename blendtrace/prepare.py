import hashlib
import json

import cv2
import numpy as np
from tqdm import tqdm

from .inference import detected_faces, load_retinaface, sampled_frames
from .runtime import atomic_write, write_json


def _save_array(path, array):
    def write(temporary):
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)

    atomic_write(path, write)


def prepare(records, output, predictor_path, n_frames, retina_device="cpu"):
    import dlib
    from imutils.face_utils import shape_to_np

    if not predictor_path.is_file():
        raise FileNotFoundError(f"Dlib landmark checkpoint is missing: {predictor_path}")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    retina = load_retinaface(retina_device)
    all_samples = []
    input_digest = hashlib.sha256()
    with predictor_path.open("rb") as handle:
        predictor_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    for record in tqdm(records, desc="Landmarks and face boxes", unit="video"):
        path = record.path.resolve()
        stat = path.stat()
        video_id = f"{path.stem}-{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
        metadata_path = output / "videos" / f"{video_id}.json"
        key = {"video": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
               "n_frames": n_frames, "label": record.label, "method": record.method,
               "retina_device": retina_device, "predictor": str(predictor_path.resolve()),
               "predictor_sha256": predictor_digest}
        input_digest.update(json.dumps(key, sort_keys=True).encode())
        if metadata_path.is_file():
            cached = json.loads(metadata_path.read_text())
            if cached["key"] == key and all(
                (output / item[field]).is_file()
                for item in cached["samples"] for field in ("image", "landmarks", "boxes")
            ):
                all_samples.extend(cached["samples"])
                continue

        samples = []
        for index, _, frame in sampled_frames(path, n_frames):
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = [shape_to_np(predictor(image, box)) for box in detector(image, 1)]
            if not landmarks:
                continue
            faces = detected_faces(image, retina)
            if not faces:
                continue
            landmarks.sort(key=lambda points: np.prod(np.ptp(points, axis=0)), reverse=True)
            faces.sort(key=lambda face: np.prod(np.ptp(np.reshape(face["bbox"], (2, 2)), axis=0)), reverse=True)
            boxes = [np.asarray([face["bbox"][:2], face["bbox"][2:], *face["landmarks"]]) for face in faces]
            encoded, contents = cv2.imencode(".png", frame)
            if not encoded:
                raise RuntimeError(f"Could not encode training image {path}, frame {index}")
            image_path = output / "frames" / video_id / f"{index:06d}.png"
            landmark_path = output / "landmarks" / video_id / f"{index:06d}.npy"
            boxes_path = output / "retina" / video_id / f"{index:06d}.npy"
            _save_array(landmark_path, np.stack(landmarks))
            _save_array(boxes_path, np.stack(boxes))
            atomic_write(image_path, lambda target: target.write_bytes(contents.tobytes()))
            samples.append({"image": str(image_path.relative_to(output)),
                            "landmarks": str(landmark_path.relative_to(output)),
                            "boxes": str(boxes_path.relative_to(output)), "video": str(path),
                            "video_id": video_id, "frame": index,
                            "label": record.label, "method": record.method})

        write_json(metadata_path, {"key": key, "samples": samples})
        all_samples.extend(samples)

    if not all_samples:
        raise ValueError("No frames have both Dlib landmarks and RetinaFace detections")
    write_json(output / "samples.json", all_samples)
    return {"videos": len(records), "videos_with_valid_frames": len({item["video"] for item in all_samples}),
            "frames": len(all_samples), "index": str(output / "samples.json"),
            "inputs_sha256": input_digest.hexdigest()}
