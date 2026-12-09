import argparse
import json
import sys
from pathlib import Path

from .data import PAPER_COUNTS, benchmark_records, check_records, ff_split, read_csv_manifest
from .runtime import ARCHITECTURES, DATA, ROOT, RUNS, WEIGHTS, configure_runtime, write_json


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return result


def make_parser():
    parser = argparse.ArgumentParser(description="Reproduce SBI locally on macOS")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check dependencies, checkpoints and dataset readiness")

    def execution(command):
        command.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")

    def scoring(command, *, video_frames=True):
        execution(command)
        command.add_argument("--weights", type=Path, default=WEIGHTS / "FFraw.tar")
        command.add_argument("--retina-device", choices=("cpu", "mps"), default="cpu")
        command.add_argument("--batch-size", type=positive, default=8)
        if video_frames:
            command.add_argument("--frames", type=positive, default=32)

    for operation in ("image", "video"):
        command = commands.add_parser(operation, help=f"score one {operation} with a trained SBI checkpoint")
        command.add_argument("path", type=Path)
        command.add_argument("--out", type=Path)
        scoring(command)

    def data_options(command):
        command.add_argument("--data-dir", type=Path, default=DATA)
        command.add_argument("--compression", choices=("raw", "c23", "c40"), default="raw")

    command = commands.add_parser("evaluate", help="calculate video ROC-AUC and AP")
    data_options(command)
    scoring(command)
    command.add_argument("--dataset", choices=tuple(PAPER_COUNTS))
    command.add_argument("--manifest", type=Path, help="CSV columns path,label[,method]")
    command.add_argument("--allow-subset", action="store_true", help="explicitly allow incomplete test sets")
    command.add_argument("--out", type=Path, required=True)

    command = commands.add_parser("paper-eval", help="evaluate all available paper test sets using one checkpoint")
    data_options(command)
    scoring(command)
    command.add_argument("--df1-manifest", type=Path)
    command.add_argument("--out", type=Path, required=True)

    from .paper_protocol import GROUPS

    command = commands.add_parser("paper-run", help="run the experiments for SBI Tables 1–9, Figures 4–6 and Section 5")
    scoring(command, video_frames=False)
    command.add_argument("--data-dir", type=Path, default=DATA)
    command.add_argument("--manifests", type=Path, help="directory of supplementary split and image manifests")
    command.add_argument("--tables", nargs="+", choices=GROUPS, default=list(GROUPS), metavar="PART")
    command.add_argument("--train-batch-size", type=positive, default=32)
    command.add_argument("--workers", type=nonnegative, default=0)
    command.add_argument("--seed", type=int, default=5)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--check", action="store_true", help="report missing inputs without training or inference")
    command.add_argument("--smoke", action="store_true", help="run the selected experiments on synthetic fixtures")

    command = commands.add_parser("prepare", help="extract annotated frames for SBI or supervised training")
    data_options(command)
    command.add_argument("--split", choices=("train", "val", "test"), default="train")
    command.add_argument("--manifest", type=Path, help="CSV columns path,label[,method]; default uses FF++ split")
    command.add_argument("--include-fakes", action="store_true", help="prepare the real and fake videos for supervised training")
    command.add_argument("--allow-subset", action="store_true")
    command.add_argument("--frames", type=positive, default=32, help="candidate frames per video before landmark filtering")
    command.add_argument("--retina-device", choices=("cpu", "mps"), default="cpu")
    command.add_argument("--landmarks", type=Path, default=WEIGHTS / "shape_predictor_81_face_landmarks.dat")
    command.add_argument("--out", type=Path, required=True)

    command = commands.add_parser("train", help="train SBI, ablations or the FF++ supervised comparison")
    execution(command)
    command.add_argument("--train-data", type=Path, required=True)
    command.add_argument("--val-data", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--architecture", choices=ARCHITECTURES, default="efficientnet-b4")
    command.add_argument("--generation", choices=("sbi", "supervised", "bi", "bi20", "sbi-bi", "bi-st", "i2g"), default="sbi")
    command.add_argument("--ablation", choices=("none", "no-source", "no-target", "no-source-target", "no-resize-translation"), default="none")
    command.add_argument("--hull", choices=("face-xray", "convex"), default="face-xray")
    command.add_argument("--optimizer", choices=("sam", "adam"), default="sam")
    command.add_argument("--schedule", choices=("sbi", "pcl"), default="sbi")
    command.add_argument("--learning-rate", type=float, default=0.001)
    command.add_argument("--epochs", type=positive, default=100)
    command.add_argument("--image-size", type=positive, default=380)
    command.add_argument("--batch-size", type=positive, default=32)
    command.add_argument("--frames-per-video", type=positive, default=8)
    command.add_argument("--workers", type=nonnegative, default=0)
    command.add_argument("--seed", type=int, default=5)
    command.add_argument("--resume", type=Path)
    command.add_argument("--random-init", action="store_true", help="mechanical tests without ImageNet weights")

    command = commands.add_parser("smoke", help="exercise training, checkpoint reload and metrics on public illustrative media")
    execution(command)
    command.add_argument("--out", type=Path)
    command.add_argument("--train-size", type=positive, default=96)
    command.add_argument("--imagenet", action="store_true", help="use pretrained rather than random initialization")

    command = commands.add_parser("cam", help="render Grad-CAM++ for an image or one video frame")
    scoring(command)
    command.add_argument("path", type=Path)
    command.add_argument("--frame", type=nonnegative)
    command.add_argument("--out", type=Path, required=True)

    command = commands.add_parser("embedding", help="plot t-SNE of pooled face features for labeled frame groups")
    scoring(command)
    command.add_argument("--manifest", type=Path, required=True, help="CSV columns path,group")
    command.add_argument("--out", type=Path, required=True)

    command = commands.add_parser("preview", help="export paired real/SBI images from prepared frames")
    command.add_argument("--prepared", type=Path, required=True)
    command.add_argument("--count", type=positive, default=4)
    command.add_argument("--out", type=Path, required=True)

    command = commands.add_parser("evaluate-images", help="evaluate the full-image synthesis limitation with a labeled image manifest")
    scoring(command)
    command.add_argument("--manifest", type=Path, required=True, help="CSV columns path,label[,method]")
    command.add_argument("--out", type=Path, required=True)
    return parser


def _doctor():
    import platform
    from importlib.metadata import version

    import torch

    benchmarks = {}
    for name, expected in PAPER_COUNTS.items():
        try:
            records = check_records(benchmark_records(DATA, name), expected=expected)
        except (OSError, ValueError) as error:
            benchmarks[name] = str(error)
        else:
            benchmarks[name] = len(records)
    return {"platform": platform.platform(), "python": sys.version.split()[0],
            "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
            "packages": {name: version(name) for name in ("torch", "torchvision", "dlib", "albumentations", "retinaface-pytorch")},
            "files": {name: (WEIGHTS / name).is_file() for name in ("FFraw.tar", "FFc23.tar", "shape_predictor_81_face_landmarks.dat")},
            "benchmarks": benchmarks, "workspace": str(ROOT)}


def _evaluate(args, all_datasets=False):
    from .inference import Scorer, evaluate

    if not all_datasets:
        records = benchmark_records(args.data_dir, args.dataset, args.manifest, args.compression)
        expected = PAPER_COUNTS.get(args.dataset)
        records = check_records(records, expected=expected, allow_subset=args.allow_subset)
        scorer = Scorer(args.weights, args.device, args.batch_size, args.retina_device)
        official_manifest = args.manifest is None or args.dataset == "DF1.0"
        full = (expected is not None and official_manifest and not args.allow_subset
                and args.frames == 32 and args.compression == "raw")
        return evaluate(scorer, records, args.weights, args.frames, args.out, args.dataset or "manifest", full)

    run = {"results": {}, "missing": {}}
    scorer = None
    for name, expected in PAPER_COUNTS.items():
        if name in run["results"].get("FF", {}).get("by_method", {}):
            combined = run["results"]["FF"]
            run["results"][name] = {**combined["by_method"][name], "dataset": name,
                                    "full_protocol": combined["full_protocol"], "scores_source": "FF/scores.csv"}
            continue
        manifest = args.df1_manifest if name == "DF1.0" else None
        try:
            records = check_records(benchmark_records(args.data_dir, name, manifest, args.compression), expected=expected)
        except (OSError, ValueError) as error:
            run["missing"][name] = str(error)
            continue
        if scorer is None:
            scorer = Scorer(args.weights, args.device, args.batch_size, args.retina_device)
        run["results"][name] = evaluate(scorer, records, args.weights, args.frames, args.out / name, name,
                                        args.frames == 32 and args.compression == "raw")
    write_json(args.out / "paper-eval.json", run)
    return run


def _run(args):
    if args.command == "doctor":
        return _doctor()
    if args.command in ("video", "image"):
        from .inference import Scorer

        scorer = Scorer(args.weights, args.device, args.batch_size, args.retina_device)
        result = scorer.video(args.path, args.frames) if args.command == "video" else scorer.image(args.path)
        if args.out:
            write_json(args.out, result)
        return result
    if args.command in ("evaluate", "paper-eval"):
        return _evaluate(args, all_datasets=args.command == "paper-eval")
    if args.command == "paper-run":
        from .paper import run_paper

        args.manifests = (args.manifests or args.data_dir / "manifests").resolve()
        if args.train_batch_size < 2 or args.train_batch_size % 2:
            raise ValueError("--train-batch-size must be a positive even number")
        return run_paper(args)
    if args.command == "prepare":
        from .prepare import prepare

        if args.manifest:
            records = read_csv_manifest(args.manifest)
            if not args.include_fakes:
                records = [record for record in records if record.label == 0]
        else:
            records = ff_split(args.data_dir, args.split, args.compression, real_only=not args.include_fakes)
        expects_fakes = args.include_fakes and args.manifest is None
        original_count = sum(record.label == 0 for record in records)
        expected = (original_count, 4 * original_count) if expects_fakes else None
        return prepare(check_records(records, expected=expected, allow_subset=args.allow_subset, both_classes=expects_fakes),
                       args.out, args.landmarks, args.frames, args.retina_device)
    if args.command == "train":
        from .training import train

        if args.learning_rate <= 0:
            raise ValueError("--learning-rate must be positive")
        return train(args)
    if args.command == "smoke":
        from .smoke import smoke

        return smoke(args.out, args.device, args.train_size, args.imagenet)
    if args.command in ("cam", "embedding", "preview", "evaluate-images"):
        from .qualitative import cam, embedding, evaluate_images, preview

        return {"cam": cam, "embedding": embedding, "preview": preview, "evaluate-images": evaluate_images}[args.command](args)
    raise ValueError(args.command)


def main():
    configure_runtime()
    args = make_parser().parse_args()
    try:
        result = _run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"BlendTrace: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.command == "paper-eval" and result["missing"]:
        return 1
    if args.command == "paper-run":
        if result["statuses"].get("failed"):
            return 1
        if result["statuses"].get("blocked"):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
