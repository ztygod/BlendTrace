import csv
import os

import cv2
import numpy as np
from skimage.data import astronaut

from .data import METHODS
from .runtime import atomic_write, write_json
from .smoke import _write_video


def _manifest(path, rows):
    def write(temporary):
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "label", "method"))
            writer.writerows(rows)

    atomic_write(path, write)


def make_fixtures(root):
    """Create small inputs in the same on-disk layouts as the benchmark loaders."""
    data = root / "data"
    manifests = data / "manifests"
    media = root / "media"
    portrait = astronaut()
    source = {}
    for index in range(6):
        real = np.roll(portrait, index * 3, axis=1)
        fake = real.copy()
        fake[78:119, 181:270] = (0.82 * fake[78:119, 181:270] + 27).astype(np.uint8)
        for label, image in enumerate((real, fake)):
            filename = media / f"{index}-{label}.mp4"
            if not filename.is_file():
                atomic_write(filename, lambda temporary: _write_fixture(temporary, image))
            source[index, label] = filename
            still = media / f"{index}-{label}.png"
            if not still.is_file():
                ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError(f"Cannot encode smoke image {still}")
                atomic_write(still, lambda temporary: temporary.write_bytes(encoded.tobytes()))

    def add(relative, index, label):
        destination = data / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            os.link(source[index, label], destination)
        return destination

    ff = "FaceForensics++"
    for split, pair in {"train": (0, 1), "val": (2, 3), "test": (4, 5)}.items():
        write_json(data / ff / f"{split}.json", [[f"{index:03}" for index in pair]])
        for index, other in (pair, pair[::-1]):
            add(f"{ff}/original_sequences/youtube/raw/videos/{index:03}.mp4", index, 0)
            for method in METHODS + ("FaceShifter",):
                add(f"{ff}/manipulated_sequences/{method}/raw/videos/{index:03}_{other:03}.mp4", index, 1)
    df1_real = add(f"{ff}/original_sequences/youtube/c23/videos/004.mp4", 4, 0)
    df1_fake = add("DeeperForensics/end_to_end/004_005.mp4", 5, 1)
    _manifest(manifests / "DF1.0-test.csv", [(df1_real, 0, "real"), (df1_fake, 1, "DF1.0")])
    add(f"{ff}/original_sequences/actors/raw/videos/real.mp4", 4, 0)
    add(f"{ff}/manipulated_sequences/DeepFakeDetection/raw/videos/fake.mp4", 5, 1)

    cdf_real = add("Celeb-DF-v2/Celeb-real/004.mp4", 4, 0)
    cdf_fake = add("Celeb-DF-v2/Celeb-synthesis/005.mp4", 5, 1)
    cdf_list = f"1 Celeb-real/{cdf_real.name}\n0 Celeb-synthesis/{cdf_fake.name}\n"
    atomic_write(data / "Celeb-DF-v2/List_of_testing_videos.txt", lambda path: path.write_text(cdf_list))
    dfdc_real = add("DFDC/videos/real.mp4", 4, 0)
    dfdc_fake = add("DFDC/videos/fake.mp4", 5, 1)
    labels = f"filename,label\n{dfdc_real.name},0\n{dfdc_fake.name},1\n"
    atomic_write(data / "DFDC/labels.csv", lambda path: path.write_text(labels))
    atomic_write(manifests / "dfdc_all_vids.txt", lambda path: path.write_text("real\nfake\n"))
    dfdcp = {
        "original_videos/real.mp4": {"label": "real", "set": "test"},
        "method_A/fake.mp4": {"label": "fake", "set": "test"},
    }
    for index, relative in enumerate(dfdcp):
        add(f"DFDCP/{relative}", index + 4, index)
    for index in range(4):
        relative = f"original_videos/{index:03}.mp4"
        add(f"DFDCP/{relative}", index, 0)
        dfdcp[relative] = {"label": "real", "set": "train"}
    write_json(data / "DFDCP/dataset.json", dfdcp)
    add("FFIW/FFIW10K-v1-release/source/val/videos/real.mp4", 4, 0)
    add("FFIW/FFIW10K-v1-release/target/val/videos/fake.mp4", 5, 1)

    for dataset, directory in {
        "CDF": "Celeb-DF-v2/Celeb-real",
        "FFIW": "FFIW/FFIW10K-v1-release/source/train/videos",
    }.items():
        for index in range(4):
            add(f"{directory}/{index:03}.mp4", index, 0)
    _manifest(manifests / "full-image-synthesis.csv", [(media / "4-0.png", 0, "real"),
                                                      (media / "5-1.png", 1, "synthetic_fixture")])
    return data, manifests


def _write_fixture(temporary, image):
    # OpenCV chooses its container from the file suffix.
    video = temporary.with_suffix(".mp4")
    try:
        _write_video(video, image)
        video.replace(temporary)
    finally:
        video.unlink(missing_ok=True)
