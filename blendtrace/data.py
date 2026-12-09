import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
PAPER_COUNTS = {
    "FF": (140, 560), **{method: (140, 140) for method in METHODS},
    "CDF": (178, 340), "DFD": (363, 3068), "DFDC": (2500, 2500),
    "DFDCP": (276, 501), "FFIW": (250, 250), "FSh": (140, 140),
    "DF1.0": (140, 140),
}


@dataclass(frozen=True)
class Video:
    path: Path
    label: int
    method: str = ""


def read_csv_manifest(path):
    """Read explicit video paths, with paths relative to the manifest by default."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected CSV columns path,label in {path}")
        records = []
        for row in reader:
            if not row["path"] or row["label"] not in ("0", "1"):
                raise ValueError(f"{path}:{reader.line_num}: path and binary label required")
            records.append(Video(path.parent / row["path"], int(row["label"]), row.get("method") or ""))
        return records


def _require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file is missing: {path}")
    return path


def _videos(directory, label, method=""):
    return [Video(path, label, method) for path in sorted(directory.glob("*.mp4"))]


def ff_split(root, phase="test", compression="raw", dataset="FF", real_only=False):
    root = root / "FaceForensics++"
    pairs = json.loads(_require_file(root / f"{phase}.json").read_text())
    ids = {video_id for pair in pairs for video_id in pair}
    originals = root / "original_sequences" / "youtube" / compression / "videos"
    videos = [Video(originals / f"{video_id}.mp4", 0, "real") for video_id in sorted(ids)]
    if real_only:
        return videos
    methods = METHODS if dataset == "FF" else ("FaceShifter" if dataset == "FSh" else dataset,)
    for method in methods:
        directory = root / "manipulated_sequences" / method / compression / "videos"
        videos.extend(record for record in _videos(directory, 1, method)
                      if record.path.stem.split("_")[0] in ids)
    return videos


def _cdf(root):
    directory = root / "Celeb-DF-v2"
    test_list = _require_file(directory / "List_of_testing_videos.txt")
    videos = []
    for line in test_list.read_text().splitlines():
        if not line.strip():
            continue
        real_label, relative = line.split(maxsplit=1)
        category, filename = Path(relative).parts
        published = directory / category / filename
        upstream = directory / category / "videos" / filename
        videos.append(Video(upstream if upstream.exists() else published, 1 - int(real_label), category))
    return videos


def _dfdc(root):
    directory = root / "DFDC"
    with _require_file(directory / "labels.csv").open(newline="", encoding="utf-8-sig") as handle:
        return [Video(directory / "videos" / row["filename"], int(row["label"])) for row in csv.DictReader(handle)]


def _dfdcp(root, phase="test"):
    directory = root / "DFDCP"
    release = json.loads(_require_file(directory / "dataset.json").read_text())
    by_name = defaultdict(list)
    for path in directory.rglob("*.mp4"):
        by_name[path.name].append(path)
    videos = []
    for relative, item in release.items():
        if item["set"] != phase:
            continue
        direct = directory / relative
        matches = by_name[direct.name]
        if not direct.is_file() and len(matches) > 1:
            category = Path(relative).parts[0]
            matches = [path for path in matches if category in path.relative_to(directory).parts]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous DFDCP file for {relative}; supply an explicit manifest")
        path = direct if direct.is_file() or not matches else matches[0]
        videos.append(Video(path, int(item["label"] == "fake")))
    return videos


def training_real_pool(root, dataset):
    if dataset == "CDF":
        directory = root / "Celeb-DF-v2"
        records = {}
        for category in ("Celeb-real", "Youtube-real"):
            for location in (directory / category, directory / category / "videos"):
                records.update({(category, item.path.name): item for item in _videos(location, 0, category)})
        tests = {(item.method, item.path.name) for item in _cdf(root)}
        return [item for key, item in sorted(records.items()) if key not in tests]
    if dataset == "DFDCP":
        return [item for item in _dfdcp(root, phase="train") if item.label == 0]
    if dataset == "FFIW":
        return _videos(root / "FFIW/FFIW10K-v1-release/source/train/videos", 0, "real")
    raise ValueError(f"Unsupported Table 6 training dataset: {dataset}")


def dfdc_lipforensics(root, manifest, *, expected_count=3215):
    names = [Path(line.strip()).stem for line in manifest.read_text().splitlines() if line.strip()]
    if len(names) != len(set(names)) or (expected_count is not None and len(names) != expected_count):
        raise ValueError(f"Expected {expected_count} unique video names in {manifest}; found {len(set(names))}")
    labels = {record.path.stem: record for record in _dfdc(root)}
    missing = set(names) - labels.keys()
    if missing:
        raise ValueError(f"DFDC labels are missing for {len(missing)} subset videos, for example {sorted(missing)[0]}")
    return check_records([labels[name] for name in names])


def benchmark_records(data_root, dataset, manifest=None, compression="raw"):
    if manifest is not None:
        return read_csv_manifest(manifest)
    if dataset in ("FF", "FSh", *METHODS):
        return ff_split(data_root, compression=compression, dataset=dataset)
    if dataset == "CDF":
        return _cdf(data_root)
    if dataset == "DFDC":
        return _dfdc(data_root)
    if dataset == "DFDCP":
        return _dfdcp(data_root)
    if dataset == "DFD":
        root = data_root / "FaceForensics++"
        return (_videos(root / "original_sequences/actors/raw/videos", 0)
                + _videos(root / "manipulated_sequences/DeepFakeDetection/raw/videos", 1))
    if dataset == "FFIW":
        root = data_root / "FFIW/FFIW10K-v1-release"
        return _videos(root / "source/val/videos", 0) + _videos(root / "target/val/videos", 1)
    if dataset == "DF1.0":
        raise ValueError("DF1.0 requires --manifest: 140 FF++ c23 original test videos and their 140 DF1.0 counterparts")
    raise ValueError("Specify a benchmark or --manifest")


def check_records(records, expected=None, allow_subset=False, both_classes=True):
    if not records:
        raise ValueError("No videos were found")
    missing = [record.path for record in records if not record.path.is_file()]
    if missing and not allow_subset:
        raise FileNotFoundError(f"{len(missing)} video files are missing, for example {missing[0]}")
    records = [record for record in records if record.path.is_file()]
    counts = Counter(record.label for record in records)
    if not records or set(counts) - {0, 1} or (both_classes and set(counts) != {0, 1}):
        raise ValueError(f"Insufficient video labels or files: {dict(counts)}")
    if len({record.path.resolve() for record in records}) != len(records):
        raise ValueError("A video appears more than once in the manifest")
    if expected and (counts[0], counts[1]) != expected and not allow_subset:
        raise ValueError(f"Paper test set expects {expected[0]} real and {expected[1]} fake videos; found {counts[0]} and {counts[1]}")
    return records
