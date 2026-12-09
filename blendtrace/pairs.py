import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import albumentations as alb
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from vendor.face_xray.DeepFakeMask import components, dfl_full, extended, facehull

from .runtime import ROOT


sys.path.append(str(ROOT / "vendor/sbi/src"))
from utils.blend import dynamic_blend
from utils.funcs import IoUfrom2bboxes, crop_face
from utils.sbi import SBI_Dataset


@dataclass(frozen=True)
class Sample:
    image: Path
    landmarks: Path
    boxes: Path
    video: str
    frame: int
    label: int
    method: str


def prepared_samples(directory, frames_per_video):
    by_video = defaultdict(list)
    for item in json.loads((directory / "samples.json").read_text()):
        sample = Sample(directory / item["image"], directory / item["landmarks"], directory / item["boxes"],
                        item["video"], item["frame"], item["label"], item.get("method", ""))
        by_video[sample.video].append(sample)
    samples = []
    for frames in by_video.values():
        frames.sort(key=lambda sample: sample.frame)
        if len(frames) > frames_per_video:
            frames = [frames[round(index)] for index in np.linspace(0, len(frames) - 1, frames_per_video)]
        samples.extend(frames)
    return samples


def largest_landmarks(sample):
    return np.load(sample.landmarks, allow_pickle=False)[0].astype(np.int32)


def load_face(sample):
    with Image.open(sample.image) as image:
        rgb = np.asarray(image.convert("RGB"))
    landmarks = largest_landmarks(sample)
    bounds = np.concatenate([landmarks.min(axis=0), landmarks.max(axis=0)])
    candidates = np.load(sample.boxes, allow_pickle=False)[:2]
    box = max(candidates, key=lambda candidate: IoUfrom2bboxes(bounds, candidate.flatten()))
    return rgb, landmarks, box


def resize_face(rgb, size):
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1).astype(np.float32) / 255


def _mask(image, landmark, hull):
    if hull == "face-xray":
        kind = random.choice((dfl_full, extended, components, facehull))
        return (kind(landmarks=landmark.astype(np.int32), face=image, channels=3).mask[:, :, 0] / 255).astype(np.float32)
    mask = np.zeros(image.shape[:2], dtype=np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(landmark.astype(np.int32)), 1)
    return mask


class TrainingImages(SBI_Dataset):
    """Keep the upstream crop, transforms and SBI blend, with explicit input splits."""

    def __init__(self, samples, phase, size, ablation, generation, hull):
        self.phase = phase
        self.size = size
        self.ablation = ablation
        self.generation = generation
        self.hull = hull
        self.samples = samples if generation == "supervised" else [item for item in samples if item.label == 0]
        if not self.samples:
            raise ValueError(f"The {phase} set has no usable frames")
        self.transforms = self.get_transforms()
        self.source_transforms = self.get_source_transforms()
        if generation in ("bi", "bi20", "sbi-bi", "bi-st", "i2g"):
            groups = {sample.video for sample in self.samples}
            if len(groups) < 2:
                raise ValueError(f"{phase}: BI requires real frames from at least two videos")
            landmarks = []
            for sample in self.samples:
                points = largest_landmarks(sample)[:68].astype(np.float32)
                points -= points.mean(0)
                points /= max(np.linalg.norm(points), 1e-6)
                landmarks.append(points.reshape(-1))
            self.landmark_vectors = np.stack(landmarks)
            largest_group = max(Counter(item.video for item in self.samples).values())
            self.neighbors = NearestNeighbors(n_neighbors=min(len(self.samples), 100 + largest_group)).fit(self.landmark_vectors)
            self.neighbor_candidates = {}
            self.distort = alb.PiecewiseAffine(scale=(0.01, 0.15), p=1)
        if generation == "i2g":
            self.transforms = alb.Compose([
                alb.ImageCompression(quality_lower=60, quality_upper=100, p=0.5),
                alb.OneOf([alb.GaussNoise(), alb.GaussianBlur()], p=0.3),
                alb.ColorJitter(p=0.4),
                alb.CoarseDropout(max_holes=2, max_height=24, max_width=24, p=0.2),
            ], additional_targets={"image1": "image"})

    def __len__(self):
        return len(self.samples)

    def _source_target(self, source, target):
        if np.random.rand() < 0.5:
            if self.ablation not in ("no-source", "no-source-target"):
                source = self.source_transforms(image=source)["image"]
        elif self.ablation not in ("no-target", "no-source-target"):
            target = self.source_transforms(image=target)["image"]
        return source, target

    def _sbi(self, image, landmarks):
        mask_landmarks = landmarks[:68] if np.random.rand() < 0.25 else landmarks
        mask = _mask(image, mask_landmarks, self.hull)
        source, target = self._source_target(image.copy(), image)
        if self.ablation == "no-resize-translation":
            mask = alb.ElasticTransform(alpha=50, sigma=7, alpha_affine=0, p=1)(image=source, mask=mask)["mask"]
        else:
            source, mask = self.randaffine(source, mask)
        if not np.any(mask):
            raise ValueError("SBI mask has no support after deformation")
        fake, _ = dynamic_blend(source, target, mask)
        return target, fake.astype(np.uint8)

    def _align_candidate(self, index, image, landmarks, count):
        if index not in self.neighbor_candidates:
            neighbors = self.neighbors.kneighbors(self.landmark_vectors[index:index + 1], return_distance=False)[0]
            self.neighbor_candidates[index] = [i for i in neighbors if self.samples[i].video != self.samples[index].video]
        candidates = self.neighbor_candidates[index]
        source, source_points, _ = load_face(self.samples[random.choice(candidates[:count])])
        affine, _ = cv2.estimateAffinePartial2D(source_points[:68], landmarks[:68], method=cv2.LMEDS)
        if affine is None:
            raise ValueError("Source/target landmark alignment failed")
        return cv2.warpAffine(source, affine, image.shape[:2][::-1], borderMode=cv2.BORDER_REFLECT_101)

    def _bi(self, index, image, landmarks):
        count = 20 if self.generation == "bi20" else 100
        source = self._align_candidate(index, image, landmarks, count)
        if self.generation == "bi-st":
            source, image = self._source_target(source, image)
        mask = _mask(image, landmarks[:68], self.hull)
        mask = self.distort(image=image, mask=mask)["mask"]
        if not np.any(mask):
            mask = _mask(image, landmarks[:68], "convex")
        region = mask > 0.5
        if not np.any(region):
            region = mask > 0
        source = np.clip(source.astype(np.float32) + image[region].mean(0) - source[region].mean(0), 0, 255)
        alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2, np.ptp(landmarks[:, 0]) / 24))[:, :, None]
        return image, (source * alpha + image * (1 - alpha)).astype(np.uint8)

    def _i2g(self, index, image, landmarks):
        """Paper-based I2G approximation used with a standalone classifier."""
        source = self._align_candidate(index, image, landmarks, 20)
        mask = _mask(image, landmarks[:68], "convex")
        height, width = mask.shape
        y, x = np.indices((height, width), dtype=np.float32)
        scale = max(height, width) / 256
        shifts = np.random.normal(0, np.random.uniform(6, 12) * scale, (4, 4, 2)).astype(np.float32)
        dx, dy = cv2.resize(shifts, (width, height), interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1)
        warped = cv2.remap(mask, x + dx, y + dy, interpolation=cv2.INTER_LINEAR)
        support = np.uint8((warped > 0.5) * 255)
        left, top, w, h = cv2.boundingRect(support)
        style = random.choice(("alpha", "normal", "mixed"))
        if style != "alpha" and w >= 4 and h >= 4 and left > 0 and top > 0 and left + w < width and top + h < height:
            mode = cv2.NORMAL_CLONE if style == "normal" else cv2.MIXED_CLONE
            fake = cv2.seamlessClone(source, image, support, (left + w // 2, top + h // 2), mode)
        else:
            alpha = cv2.GaussianBlur(warped, (0, 0), sigmaX=max(1, 3 * scale))[:, :, None]
            fake = np.uint8(source * alpha + image * (1 - alpha))
        return image, fake

    def __getitem__(self, index):
        sample = self.samples[index]
        image, points, box = load_face(sample)
        points = self.reorder_landmark(points)
        if self.phase == "train" and np.random.rand() < 0.5:
            image, _, points, box = self.hflip(image, None, points, box)
        if self.generation == "supervised":
            face = crop_face(image, points, box, crop_by_bbox=True, only_img=True, phase=self.phase)
            if self.phase == "train":
                face = self.transforms(image=face, image1=face)["image"]
            return resize_face(face, self.size), sample.label
        image, points, box, _ = crop_face(image, points, box, margin=True, crop_by_bbox=False)
        if self.generation == "sbi" or (self.generation == "sbi-bi" and np.random.rand() < 0.5):
            real, fake = self._sbi(image, points)
        elif self.generation == "i2g":
            real, fake = self._i2g(index, image, points)
        else:
            real, fake = self._bi(index, image, points)
        if self.phase == "train":
            augmented = self.transforms(image=fake, image1=real)
            fake, real = augmented["image"], augmented["image1"]
        _, _, _, _, y0, y1, x0, x1 = crop_face(fake, points, box, crop_by_bbox=True,
                                                abs_coord=True, phase=self.phase)
        return resize_face(fake[y0:y1, x0:x1], self.size), resize_face(real[y0:y1, x0:x1], self.size)

    def collate_fn(self, batch):
        if self.generation != "supervised":
            return super().collate_fn(batch)
        faces, labels = zip(*batch)
        return {"img": torch.from_numpy(np.stack(faces)), "label": torch.tensor(labels)}
