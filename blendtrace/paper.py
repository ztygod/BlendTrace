import csv
import fcntl
import hashlib
import json
import random
from argparse import Namespace
from functools import cache
from pathlib import Path
from statistics import mean

from .data import (METHODS, PAPER_COUNTS, benchmark_records, check_records, dfdc_lipforensics, ff_split,
                   read_csv_manifest, training_real_pool)
from .paper_protocol import GROUPS, OFFICIAL_RAW, OFFICIAL_RAW_SHA256, RECIPES, TABLES, TRAIN_COUNTS
from .runtime import WEIGHTS, atomic_write, write_json


def _readiness(function):
    try:
        return function(), None
    except (OSError, ValueError) as error:
        return None, str(error)


def _paths(records):
    return {record.path.resolve() for record in records}


class PaperRun:
    def __init__(self, args):
        self.args = args
        self.output = args.out.resolve()
        self.data = args.data_dir.resolve()
        self.frames = 1 if args.smoke else 32
        self.landmarks = WEIGHTS / "shape_predictor_81_face_landmarks.dat"
        self.figures = {}
        self.limitations = {}
        self.cells = []
        self.training_splits = {}
        self.previous = {}
        previous_report = self.output / "paper-run.json"
        if previous_report.is_file():
            report = json.loads(previous_report.read_text())
            same_settings = (
                report["preflight_only"] == args.check and report["seed"] == args.seed
                and report["device"] == args.device and report["retina_device"] == args.retina_device
                and report["train_batch_size"] == (2 if args.smoke else args.train_batch_size)
                and report["weights"] == str(args.weights.resolve())
            )
            if same_settings:
                self.previous = report

    @cache
    def benchmark(self, name):
        def load():
            if name == "DFDC-LipForensics":
                return dfdc_lipforensics(self.data, self.args.manifests / "dfdc_all_vids.txt",
                                        expected_count=None if self.args.smoke else 3215)
            manifest = self.args.manifests / "DF1.0-test.csv" if name == "DF1.0" else None
            records = benchmark_records(self.data, name, manifest)
            if not self.args.smoke and name == "DF1.0":
                originals = ff_split(self.data, compression="c23", real_only=True)
                if _paths([row for row in records if row.label == 0]) != _paths(originals):
                    raise ValueError("DF1.0 real videos must be the FF++ c23 test originals")
            if not self.args.smoke and name == "FF":
                for method in METHODS:
                    check_records([row for row in records if row.label == 0 or row.method == method],
                                  expected=PAPER_COUNTS[method])
            return check_records(records, expected=None if self.args.smoke else PAPER_COUNTS[name])

        return _readiness(load)

    @cache
    def training_inputs(self, source, supervised=False):
        def load():
            if not self.landmarks.is_file():
                raise FileNotFoundError(f"Dlib landmark checkpoint is missing: {self.landmarks}")
            inputs = []
            split_paths = [self.args.manifests / f"{source}-{phase}.csv" for phase in ("train", "val")]
            provenance = "official_ffpp" if source == "FF" else "supplied_manifests"
            generated = None
            if source != "FF" and not any(path.exists() for path in split_paths):
                pool = check_records(training_real_pool(self.data, source), both_classes=False)
                size = 2 if self.args.smoke else TRAIN_COUNTS[source]
                if len(pool) <= size:
                    raise ValueError(f"{source} needs {size} training videos and a separate validation set; "
                                     f"found {len(pool)} candidate real videos")
                pool.sort(key=lambda item: item.path)
                random.Random(self.args.seed).shuffle(pool)
                generated = [pool[:size], pool[size:]]
                provenance = "seeded_split_of_published_training_pool"
                split_paths = [self.output / "splits" / f"{source}-{phase}.csv" for phase in ("train", "val")]
            for phase in ("train", "val"):
                index = len(inputs)
                if source == "FF":
                    records = ff_split(self.data, phase, real_only=not supervised)
                    real_count = TRAIN_COUNTS["FF"] if phase == "train" else 140
                    expected = (real_count, 4 * real_count if supervised else 0)
                else:
                    records = generated[index] if generated else read_csv_manifest(split_paths[index])
                    if any(row.label != 0 for row in records):
                        raise ValueError(f"{source}-{phase}.csv must contain real videos only")
                    expected = (TRAIN_COUNTS[source], 0) if phase == "train" else None
                inputs.append(check_records(records, expected=None if self.args.smoke else expected,
                                            both_classes=supervised))
            test = benchmark_records(self.data, source)
            if not test:
                raise ValueError(f"{source} test split is unavailable for the split check")
            train_paths, val_paths = map(_paths, inputs)
            overlap = (train_paths & val_paths) | ((train_paths | val_paths) & _paths(test))
            if overlap:
                raise ValueError(f"Overlapping train, validation, or test splits: {sorted(overlap)[0]}")
            if generated:
                for manifest, records in zip(split_paths, inputs, strict=True):
                    def write(path):
                        with path.open("w", newline="", encoding="utf-8") as handle:
                            writer = csv.writer(handle)
                            writer.writerow(("path", "label", "method"))
                            writer.writerows((row.path.resolve(), row.label, row.method) for row in records)

                    atomic_write(manifest, write)
            if source == "FF":
                split_paths = [self.data / "FaceForensics++" / f"{phase}.json" for phase in ("train", "val")]
            self.training_splits[f"{source}-{'supervised' if supervised else 'real'}"] = {
                "provenance": provenance, "train_videos": len(inputs[0]), "validation_videos": len(inputs[1]),
                "train_manifest": str(split_paths[0]), "validation_manifest": str(split_paths[1]),
            }
            return inputs

        return _readiness(load)

    @cache
    def prepared(self, source, supervised):
        from .prepare import prepare

        records, error = self.training_inputs(source, supervised)
        if error:
            raise ValueError(error)
        paths = []
        group = f"{source}-{'supervised' if supervised else 'real'}"
        for phase, split in zip(("train", "val"), records, strict=True):
            output = self.output / "prepared" / group / phase
            info = prepare(split, output, self.landmarks, self.frames, self.args.retina_device)
            write_json(output / "summary.json", info)
            paths.append(output)
        return paths

    @cache
    def checkpoint(self, name):
        if name == "official-ffraw":
            return self.args.weights.resolve()

        from .training import train

        recipe = RECIPES[name]
        train_data, val_data = self.prepared(recipe.source, recipe.generation == "supervised")
        output = self.output / "training" / name
        last = output / "last.tar"
        provenance = output / "prepared-inputs.json"
        inputs = [json.loads((directory / "summary.json").read_text())["inputs_sha256"]
                  for directory in (train_data, val_data)]
        if last.is_file() and (not provenance.is_file() or json.loads(provenance.read_text()) != inputs):
            raise ValueError(f"Prepared inputs changed for {name}; use a new --out for this training configuration")
        write_json(provenance, inputs)
        arguments = Namespace(
            train_data=train_data, val_data=val_data, out=output, device=self.args.device,
            architecture=recipe.architecture, generation=recipe.generation, ablation=recipe.ablation,
            hull="face-xray", optimizer=recipe.optimizer, schedule="sbi", learning_rate=0.001,
            epochs=1 if self.args.smoke else 100, image_size=96 if self.args.smoke else 380,
            batch_size=2 if self.args.smoke else self.args.train_batch_size,
            frames_per_video=1 if self.args.smoke else 8, workers=self.args.workers, seed=self.args.seed,
            resume=last if last.is_file() else None, random_init=self.args.smoke,
        )
        return Path(train(arguments)["selected"])

    @cache
    def model_blocker(self, name):
        if name == "official-ffraw":
            if not self.args.weights.is_file():
                return f"Checkpoint is missing: {self.args.weights}"
            with self.args.weights.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != OFFICIAL_RAW_SHA256:
                    return f"Expected the published FFraw checkpoint SHA-256: {self.args.weights}"
            return None
        recipe = RECIPES[name]
        return self.training_inputs(recipe.source, recipe.generation == "supervised")[1]

    @cache
    def evaluation(self, name, dataset):
        from .inference import Scorer, evaluate

        records, error = self.benchmark(dataset)
        if error:
            raise ValueError(error)
        if dataset in METHODS and self.benchmark("FF")[1] is None:
            combined, combined_file = self.evaluation(name, "FF")
            return {**combined["by_method"][dataset], "full_protocol": combined["full_protocol"],
                    "statuses": combined["by_method"][dataset]["statuses"]}, combined_file
        checkpoint = self.checkpoint(name)
        output = self.output / "evaluation" / name / dataset
        scorer = Scorer(checkpoint, self.args.device, self.args.batch_size, self.args.retina_device)
        try:
            report = evaluate(scorer, records, checkpoint, self.frames, output, dataset, not self.args.smoke)
        finally:
            del scorer
        return report, output / "metrics.json"

    def cell(self, table, name, dataset, reference, reference_ap=None):
        cell = {"table": table, "model": name, "dataset": dataset, "paper_auc_pct": reference}
        if reference_ap is not None:
            cell["paper_ap_pct"] = reference_ap
        if name == "official-ffraw" and dataset in OFFICIAL_RAW:
            cell["author_ffraw_auc_pct"] = OFFICIAL_RAW[dataset]
        reasons = [reason for reason in (self.model_blocker(name), self.benchmark(dataset)[1]) if reason]
        if reasons:
            return {**cell, "status": "blocked", "reason": " | ".join(reasons)}
        if self.args.check:
            return {**cell, "status": "ready"}
        try:
            report, metrics = self.evaluation(name, dataset)
        except (OSError, ValueError, RuntimeError) as error:
            return {**cell, "status": "failed", "reason": str(error)}
        cell.update(status="smoke" if self.args.smoke else "measured",
                    auc_pct=100 * report["auc"], ap_pct=100 * report["ap"],
                    real=report["real"], fake=report["fake"],
                    evaluation=str(metrics.relative_to(self.output)), video_statuses=report["statuses"])
        if report["statuses"].get("read_error") or not report["statuses"].get("ok"):
            cell.update(status="failed", reason="Invalid video decoding or no scored faces")
        elif not self.args.smoke:
            cell["delta_paper_auc_pp"] = round(cell["auc_pct"] - reference, 4)
            if reference_ap is not None:
                cell["delta_paper_ap_pp"] = round(cell["ap_pct"] - reference_ap, 4)
            if "author_ffraw_auc_pct" in cell:
                cell["delta_author_auc_pp"] = round(cell["auc_pct"] - cell["author_ffraw_auc_pct"], 4)
        return cell

    def table(self, number):
        table = TABLES[number]
        for recipe, references in table.rows.items():
            models = ("official-ffraw", recipe) if number in ("1", "2", "9") else (recipe,)
            for name in models:
                rows = []
                aps = table.ap or (None,) * len(table.datasets)
                for dataset, reference, ap in zip(table.datasets, references[:len(table.datasets)], aps, strict=True):
                    rows.append(self.cell(number, name, dataset, reference, ap))
                    self.cells.append(rows[-1])
                    self.save()
                if table.average:
                    statuses = {row["status"] for row in rows}
                    average = {"table": number, "model": name, "dataset": "average",
                               "paper_auc_pct": references[-1]}
                    if statuses <= {"smoke", "measured"}:
                        average.update(status=rows[0]["status"], auc_pct=mean(row["auc_pct"] for row in rows))
                        if not self.args.smoke:
                            average["delta_paper_auc_pp"] = round(average["auc_pct"] - references[-1], 4)
                    elif statuses == {"ready"}:
                        average["status"] = "ready"
                    else:
                        average.update(status="failed" if "failed" in statuses else "blocked",
                                       reason="Average requires every dataset in the row")
                    self.cells.append(average)
                    self.save()
        if number == "1":
            self.cells.append(self.cell("4.3", "sbi", "DFDC-LipForensics", 76.78))

    def save(self):
        settings = {"mode": "smoke" if self.args.smoke else "paper",
                    "data_dir": str(self.data), "manifests": str(self.args.manifests),
                    "device": self.args.device, "retina_device": self.args.retina_device,
                    "frames": self.frames, "train_batch_size": 2 if self.args.smoke else self.args.train_batch_size,
                    "seed": self.args.seed, "weights": str(self.args.weights.resolve())}
        requested = set(self.args.tables)
        refreshed_tables = requested | ({"4.3"} if "1" in requested else set())
        cells = [row for row in self.previous.get("cells", []) if row["table"] not in refreshed_tables] + self.cells
        groups = set(self.previous.get("groups", [])) | requested
        figures = self.figures if "figures" in requested else self.previous.get("figures", {})
        limitations = self.limitations if "limitations" in requested else self.previous.get("limitations", {})
        splits = {**self.previous.get("training_splits", {}), **self.training_splits}
        result = {**settings, "preflight_only": self.args.check, "groups": [group for group in GROUPS if group in groups],
                  "references": {name: table.title for name, table in TABLES.items()},
                  "implementation_notes": {
                      "bi_i2g": "Standalone, paper-based implementations of competing data generators.",
                      "training": "The published SBI recipe is applied to unpublished comparison training settings.",
                      "related_methods": "The paper's third-party detector scores remain published references.",
                  },
                  "training_splits": splits, "cells": cells,
                  "figures": figures, "limitations": limitations}
        write_json(self.output / "paper-run.json", result)

        def write_csv(path):
            fields = ("table", "model", "dataset", "status", "real", "fake", "paper_auc_pct", "auc_pct",
                      "delta_paper_auc_pp", "author_ffraw_auc_pct", "delta_author_auc_pp", "paper_ap_pct",
                      "ap_pct", "delta_paper_ap_pp", "evaluation", "reason")
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(cells)

        atomic_write(self.output / "table-results.csv", write_csv)


def run_paper(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paper-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A paper run is already using {output}") from error
        return _run_paper(args)


def _run_paper(args):
    from .paper_figures import run_figures, run_limitations

    modes = {"smoke": args.smoke, "data_dir": str(args.data_dir.resolve()),
             "manifests": str(args.manifests.resolve())}
    if args.smoke:
        import torch

        from .paper_smoke import make_fixtures

        if args.check:
            raise ValueError("Use --check for formal data and --smoke for the synthetic run")
        if args.device == "cpu" or not torch.backends.mps.is_available():
            torch.set_num_threads(4)
    run_output = args.out.resolve()
    descriptor = run_output / "paper-mode.json"
    if descriptor.is_file() and json.loads(descriptor.read_text()) != modes:
        raise ValueError("Use a separate --out directory for different data or smoke runs")
    write_json(descriptor, modes)
    if args.smoke:
        args.data_dir, args.manifests = make_fixtures(run_output / "fixtures")
    run = PaperRun(args)
    for group in dict.fromkeys(args.tables):
        if group in TABLES:
            run.table(group)
        elif group == "figures":
            run_figures(run)
        elif group == "limitations":
            run_limitations(run)
        run.save()
    statuses = [row["status"] for row in run.cells]
    statuses.extend(row["status"] for row in (*run.figures.values(), *run.limitations.values()))
    return {"report": str(run_output / "paper-run.json"), "table_csv": str(run_output / "table-results.csv"),
            "groups": args.tables, "mode": modes, "statuses": {status: statuses.count(status) for status in sorted(set(statuses))}}
