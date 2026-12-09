from argparse import Namespace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.data import astronaut

from .data import Video
from .inference import Scorer, evaluate
from .pairs import TrainingImages, prepared_samples
from .prepare import prepare
from .qualitative import cam
from .runtime import RUNS, WEIGHTS, write_json
from .training import train


def _write_video(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, rgb.shape[1::-1])
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV cannot create smoke-test video {path}")
    try:
        for i in range(6):
            shifted = np.roll(rgb, shift=i % 3, axis=1)
            writer.write(cv2.cvtColor(shifted, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def smoke(output, device, train_size, imagenet):
    output = output or RUNS / f"smoke-{datetime.now():%Y%m%d-%H%M%S}"
    if (output / "training/last.tar").exists():
        raise FileExistsError(f"A smoke test already exists in {output}; use a new --out")
    portrait = astronaut()
    train_video = output / "inputs/train-example.mp4"
    validation_video = output / "inputs/validation-example.mp4"
    fake_video = output / "inputs/self-blended-example.mp4"
    _write_video(train_video, portrait)
    _write_video(validation_video, np.roll(portrait, 12, axis=1))

    landmarks = WEIGHTS / "shape_predictor_81_face_landmarks.dat"
    train_path, val_path = output / "prepared-train", output / "prepared-val"
    train_info = prepare([Video(train_video, 0)], train_path, landmarks, 2)
    val_info = prepare([Video(validation_video, 0)], val_path, landmarks, 2)
    training = train(Namespace(train_data=train_path, val_data=val_path, out=output / "training", device=device,
                               architecture="efficientnet-b4", generation="sbi", ablation="none", hull="face-xray",
                               optimizer="sam", schedule="sbi", learning_rate=0.001, epochs=1, image_size=train_size, batch_size=2,
                               frames_per_video=2, workers=0, seed=5, resume=None, random_init=not imagenet))
    images = TrainingImages(prepared_samples(val_path, 2), "val", 380, "none", "sbi", "face-xray")
    fake, _ = images[0]
    _write_video(fake_video, np.rint(fake.transpose(1, 2, 0) * 255).astype(np.uint8))

    records = [Video(validation_video, 0, "public_example"), Video(fake_video, 1, "sbi_example")]
    outputs = {}
    checkpoints = {"official_raw": WEIGHTS / "FFraw.tar", "official_c23": WEIGHTS / "FFc23.tar",
                   "trained": Path(training["selected"])}
    for name, checkpoint in checkpoints.items():
        scorer = Scorer(checkpoint, device)
        report = evaluate(scorer, records, checkpoint, 2, output / name, "smoke", False)
        if report["statuses"].get("ok", 0) != len(records):
            raise RuntimeError(f"{name}: smoke test did not score faces in both videos")
        outputs[name] = report
    qualitative = cam(Namespace(weights=checkpoints["official_raw"], device=device, path=validation_video,
                                retina_device="cpu", frame=0, out=output / "gradcam-plus-plus.png"))
    summary = {"kind": "mechanical smoke test, not published benchmark", "train_preprocessing": train_info,
               "val_preprocessing": val_info, "training": training, "evaluations": outputs,
               "gradcam_plus_plus": qualitative}
    write_json(output / "smoke.json", summary)
    return {"summary": str(output / "smoke.json"), "verified": list(outputs) + ["dlib", "retinaface", "sam", "gradcam++"]}
