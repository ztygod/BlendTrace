import csv
from argparse import Namespace
from collections import defaultdict

from .data import PAPER_COUNTS, check_records, ff_split, read_csv_manifest
from .runtime import atomic_write


def _result(run, blockers, action):
    pending = [reason for reason in blockers if reason]
    if pending:
        return {"status": "blocked", "reason": " | ".join(pending)}
    if run.args.check:
        return {"status": "ready"}
    try:
        result = action()
    except (OSError, ValueError, RuntimeError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "smoke" if run.args.smoke else "measured", **result}


def _qualitative_args(run, **options):
    return Namespace(device=run.args.device, retina_device=run.args.retina_device,
                     batch_size=run.args.batch_size, **options)


def run_figures(run):
    from .paper import _readiness

    output = run.output / "figures"

    def original_test_videos():
        expected = None if run.args.smoke else (PAPER_COUNTS["FF"][0], 0)
        return check_records(ff_split(run.data, real_only=True), expected=expected, both_classes=False)

    originals, original_error = _readiness(original_test_videos)
    landmark_error = None if run.landmarks.is_file() else f"Dlib landmark checkpoint is missing: {run.landmarks}"
    records, test_error = run.benchmark("FF")
    blockers = (test_error, landmark_error, run.model_blocker("sbi"), run.model_blocker("supervised"))

    def example_pairs():
        from .prepare import prepare
        from .qualitative import preview

        images = output / "4" / "prepared"
        prepare(originals[:8], images, run.landmarks, 1, run.args.retina_device)
        return preview(Namespace(prepared=images, count=4, out=output / "4"))

    run.figures["4"] = _result(run, (original_error, landmark_error), example_pairs)
    run.save()

    grouped = defaultdict(list)
    for video in records or []:
        grouped[video.method].append(video)

    def comparison_frames():
        import json

        from .prepare import prepare

        prepared = output / "comparison-frames"
        examples = [video for group in grouped.values() for video in group[:12]]
        prepare(examples, prepared, run.landmarks, 1, run.args.retina_device)
        frames = defaultdict(list)
        for item in json.loads((prepared / "samples.json").read_text()):
            frames[item["method"]].append(prepared / item["image"])
        missing = set(grouped) - frames.keys()
        if missing:
            raise ValueError(f"Missing valid frames for: {', '.join(sorted(missing))}")
        return prepared, frames

    prepared = None
    prepare_error = None
    if not any(blockers) and not run.args.check:
        prepared, prepare_error = _readiness(comparison_frames)

    def saliency():
        from .inference import Scorer
        from .qualitative import cam

        _, frames = prepared
        images = {}
        for model in ("supervised", "sbi"):
            weights = run.checkpoint(model)
            scorer = Scorer(weights, run.args.device, run.args.batch_size, run.args.retina_device)
            images[model] = {}
            for method, group in frames.items():
                if method == "real":
                    continue
                args = _qualitative_args(run, weights=weights, path=group[0], frame=None,
                                         out=output / "5" / f"{model}-{method}.png")
                images[model][method] = {"input": str(group[0]), **cam(args, scorer)}
        return {"images": images}

    def embeddings():
        from .qualitative import embedding, preview

        directory, frames = prepared
        pairs = preview(Namespace(prepared=directory, count=len(frames["real"]), out=output / "6" / "sbi-pairs"))
        manifest = output / "6" / "frames.csv"
        rows = [(path, group, 0) for group, items in frames.items() for path in items]
        rows.extend((pair["sbi"], "SBI", 1) for pair in pairs["pairs"])

        def write(path):
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("path", "group", "cropped"))
                writer.writerows(rows)

        atomic_write(manifest, write)
        images = {}
        for model in ("supervised", "sbi"):
            args = _qualitative_args(run, weights=run.checkpoint(model), manifest=manifest,
                                     out=output / "6" / f"{model}.png")
            images[model] = embedding(args)
        return {"manifest": str(manifest), "images": images}

    run.figures["5"] = _result(run, (*blockers, prepare_error), saliency)
    run.save()
    run.figures["6"] = _result(run, (*blockers, prepare_error), embeddings)


def run_limitations(run):
    manifest = run.args.manifests / "full-image-synthesis.csv"

    def image_records():
        records = check_records(read_csv_manifest(manifest))
        if not run.args.smoke and len(records) != 20_000:
            raise ValueError(f"Section 5 used 20,000 images; found {len(records)} in {manifest}")
        return records

    from .paper import _readiness

    _, error = _readiness(image_records)

    def evaluate():
        from .qualitative import evaluate_images

        output = run.output / "limitations" / "full-image-synthesis"
        args = _qualitative_args(run, weights=run.checkpoint("sbi"), manifest=manifest, out=output)
        metrics = evaluate_images(args)
        if metrics["no_face"] == metrics["image_count"]:
            raise ValueError("No faces could be scored in the full-image synthesis experiment")
        return {"auc_pct": 100 * metrics["auc"], "metrics": str(output / "metrics.json")}

    result = _result(run, (error, run.model_blocker("sbi")), evaluate)
    run.limitations["full-image-synthesis"] = {"paper_auc_pct": 69.11, **result}
