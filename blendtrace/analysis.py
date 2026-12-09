"""Video analysis and explanation artifacts shared by applications."""

import cv2

from .inference import classifier_crop
from .qualitative import _frame, _write_png, blend_heatmap, cam_heatmap


def analyze_video(scorer, path, output, n_frames=32, progress=None):
    report = scorer.video(path, n_frames, progress=progress)
    if progress is not None:
        progress(report["sampled_frames"], "explaining")
    frames = sorted(report["frames"], key=lambda frame: (-frame["score"], frame["frame"]))[:3]
    for entry in frames:
        frame = _frame(path, entry["frame"])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop, (y0, y1, x0, x1) = classifier_crop(rgb, entry["bbox"], scorer.image_size)
        overlay = frame.copy()
        overlay[y0:y1, x0:x1] = blend_heatmap(frame[y0:y1, x0:x1], cam_heatmap(scorer, crop))
        _write_png(output / f"frame-{entry['frame']}.png", overlay)
        entry["heatmap"] = f"frame-{entry['frame']}.png"
    return report
