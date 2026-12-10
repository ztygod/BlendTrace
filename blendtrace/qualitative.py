import csv

import cv2
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from .data import check_records, read_csv_manifest
from .inference import Scorer, face_crops
from .runtime import atomic_write, seed_all, write_json


def _write_png(path, image):
    encoded, contents = cv2.imencode(".png", image)
    if not encoded:
        raise RuntimeError(f"Cannot encode image: {path}")
    atomic_write(path, lambda temporary: temporary.write_bytes(contents.tobytes()))


def _frame(path, frame_number):
    if frame_number is None:
        frame = cv2.imread(str(path))
    else:
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            _, frame = capture.read()
        finally:
            capture.release()
    if frame is None:
        raise ValueError(f"Cannot read image/frame: {path}, frame={frame_number}")
    return frame


def cam_heatmap(scorer, crop, *, linear_weight=None):
    model = scorer.model
    activations = []
    hook = model.cam_layer().register_forward_hook(lambda module, inputs, output: activations.append(output))
    try:
        x = torch.from_numpy(crop[None]).to(scorer.device, dtype=torch.float32).div_(255).requires_grad_()
        if linear_weight is None:
            logit = model(x)[0, 1]
        else:
            pooled = model.net.extract_features(x).mean(dim=(2, 3))[0]
            weight = torch.as_tensor(linear_weight, device=pooled.device, dtype=pooled.dtype)
            logit = pooled @ weight
        features = activations[0]
        gradient, = torch.autograd.grad(logit, features)
        with torch.no_grad():
            square = gradient.square()
            denominator = 2 * square + gradient.pow(3) * features.sum(dim=(2, 3), keepdim=True)
            alpha = torch.where(gradient != 0, square / (denominator + 1e-8), 0)
            weight = (alpha * gradient.relu()).sum(dim=(2, 3), keepdim=True)
            heat = (weight * features).sum(dim=1)[0].relu().cpu().numpy()
    finally:
        hook.remove()
    heat = np.nan_to_num(heat, nan=0, posinf=0, neginf=0)
    return heat / max(float(heat.max()), 1e-8)


def blend_heatmap(bgr, heat):
    heat = cv2.resize(heat, (bgr.shape[1], bgr.shape[0]))
    colored = cv2.applyColorMap(np.rint(255 * heat).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = 0.4 * heat[:, :, None]
    return np.uint8((1 - alpha) * bgr + alpha * colored)


def cam(args, scorer=None):
    if scorer is None:
        scorer = Scorer(args.weights, args.device, retina_device=args.retina_device)
    available = [crop for crop, _ in face_crops(_frame(args.path, args.frame), scorer.face_detector, scorer.image_size)]
    if not available:
        raise ValueError("Cannot render Grad-CAM++ without a face")
    scores = scorer.probabilities(available)
    image = available[int(np.argmax(scores))]
    bgr = cv2.cvtColor(image.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
    overlay = blend_heatmap(bgr, cam_heatmap(scorer, image))
    _write_png(args.out, np.concatenate([bgr, overlay], axis=1))
    return {"image": str(args.out), "frame": args.frame, "score": max(scores), "method": "Grad-CAM++"}


def embedding(args):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    scorer = Scorer(args.weights, args.device, args.batch_size, args.retina_device)
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "group"}.issubset(reader.fieldnames or ()):
            raise ValueError("An embedding manifest needs path,group columns")
        records = list(reader)
    vectors, groups, values = [], [], []
    hook = scorer.model.feature_layer().register_forward_pre_hook(
        lambda module, inputs: values.extend(inputs[0].detach().cpu().numpy())
    )
    skipped = 0
    try:
        with torch.inference_mode():
            for record in records:
                frame = _frame(args.manifest.parent / record["path"], None)
                if record.get("cropped") == "1":
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    crop = cv2.resize(rgb, (scorer.image_size, scorer.image_size)).transpose(2, 0, 1)
                else:
                    candidates = list(face_crops(frame, scorer.face_detector, scorer.image_size))
                    if not candidates:
                        skipped += 1
                        continue
                    crop = candidates[0][0]
                values.clear()
                scorer.probabilities([crop])
                vectors.append(values[0])
                groups.append(record["group"])
    finally:
        hook.remove()
    if len(vectors) < 3:
        raise ValueError("t-SNE needs at least three images with a detected face")
    coordinates = TSNE(n_components=2, perplexity=min(30, (len(vectors) - 1) / 2), random_state=5,
                       learning_rate="auto", init="pca").fit_transform(np.stack(vectors))
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    for name in dict.fromkeys(groups):
        subset = coordinates[np.asarray(groups) == name]
        axis.scatter(subset[:, 0], subset[:, 1], s=16, alpha=0.75, label=name)
    axis.set(title="SBI feature space", xlabel="t-SNE 1", ylabel="t-SNE 2")
    axis.legend()
    try:
        atomic_write(args.out, lambda path: figure.savefig(path, format="png", dpi=180))
    finally:
        plt.close(figure)
    return {"image": str(args.out), "samples": len(vectors), "no_face": skipped}


def preview(args):
    from .pairs import TrainingImages, prepared_samples

    seed_all(5)
    images = TrainingImages(prepared_samples(args.prepared, 8), "val", 380, "none", "sbi", "face-xray")
    pairs = []
    for index in range(min(len(images), args.count)):
        fake, real = images[index]
        paths = {}
        for kind, image in (("real", real), ("sbi", fake)):
            path = args.out / f"{index:03d}-{kind}.png"
            _write_png(path, cv2.cvtColor(np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            paths[kind] = str(path)
        pairs.append(paths)
    write_json(args.out / "pairs.json", pairs)
    return {"pairs": pairs}


def evaluate_images(args):
    records = check_records(read_csv_manifest(args.manifest))
    scorer = Scorer(args.weights, args.device, args.batch_size, args.retina_device)
    rows = []
    for item in tqdm(records, desc="Image evaluation", unit="image"):
        result = scorer.image(item.path)
        rows.append({"path": str(item.path), "label": item.label, "score": result["score"], "status": result["status"]})
    labels = [row["label"] for row in rows]
    scores = [row["score"] for row in rows]
    result = {"manifest": str(args.manifest), "checkpoint": str(args.weights), "image_count": len(rows),
              "auc": float(roc_auc_score(labels, scores)), "ap": float(average_precision_score(labels, scores)),
              "no_face": sum(row["status"] == "no_face" for row in rows)}
    write_json(args.out / "metrics.json", result)
    write_json(args.out / "scores.json", rows)
    return result
