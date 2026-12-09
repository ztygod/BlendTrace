import json

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import Detector
from .pairs import TrainingImages, prepared_samples
from .runtime import atomic_write, device_for, seed_all, write_json
from utils.sam import SAM


def _loader(samples, args, phase):
    dataset = TrainingImages(samples, phase, args.image_size, args.ablation, args.generation, args.hull)
    paired = args.generation != "supervised"
    if not paired and {item.label for item in dataset.samples} != {0, 1}:
        raise ValueError(f"The supervised {phase} set must contain both real and fake frames")
    rows_per_batch = args.batch_size // 2 if paired else args.batch_size
    if len(dataset) < rows_per_batch and phase == "train":
        raise ValueError(f"Only {len(dataset)} valid training frames; lower --batch-size or add videos")
    return DataLoader(dataset, batch_size=rows_per_batch, shuffle=phase == "train",
                      drop_last=phase == "train", collate_fn=dataset.collate_fn, num_workers=args.workers)


def train(args):
    device = device_for(args.device)
    seed_all(args.seed)
    train_samples = prepared_samples(args.train_data, args.frames_per_video)
    val_samples = prepared_samples(args.val_data, args.frames_per_video)
    overlap = {item.video for item in train_samples} & {item.video for item in val_samples}
    if overlap:
        raise ValueError(f"The same video is in training and validation: {next(iter(overlap))}")
    if args.batch_size < 2 or args.batch_size % 2:
        raise ValueError("--batch-size must be a positive even number of images")
    train_loader = _loader(train_samples, args, "train")
    val_loader = _loader(val_samples, args, "val")
    model = Detector(args.architecture, pretrained=not (args.random_init or args.resume)).to(device)
    loss_function = nn.CrossEntropyLoss()
    if args.optimizer == "sam":
        optimizer = SAM(model.parameters(), torch.optim.SGD, lr=args.learning_rate, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    base_optimizer = optimizer.base_optimizer if args.optimizer == "sam" else optimizer
    config = {name: str(value.resolve()) if name in {"train_data", "val_data"} else value
              for name, value in vars(args).items()
              if name in {"train_data", "val_data", "architecture", "image_size", "optimizer", "learning_rate", "schedule",
                          "ablation", "generation", "hull", "seed", "frames_per_video", "batch_size", "epochs"}}
    if args.resume:
        if args.resume.resolve() != (args.out / "last.tar").resolve():
            raise ValueError("Resume from the last.tar in the same output directory")
        saved = torch.load(args.resume, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume with the same training configuration and prepared datasets")
        model.load_state_dict(saved["model"])
        base_optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    else:
        history = []
        if (args.out / "last.tar").exists():
            raise FileExistsError(f"{args.out} already has a run; use --resume or a different --out")

    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "config.json", {**config, "device": str(device), "random_init": args.random_init,
                                         "train_frames": len(train_loader.dataset), "val_frames": len(val_loader.dataset)})
    for epoch in range(len(history), args.epochs):
        seed_all(args.seed + epoch)
        decay_start = int(args.epochs * 0.75)
        rate = args.learning_rate * (1 - max(0, epoch - decay_start) / (args.epochs - decay_start))
        for group in optimizer.param_groups:
            group["lr"] = rate

        model.train()
        training_losses = []
        for batch in tqdm(train_loader, desc=f"Train {epoch + 1}/{args.epochs}", unit="batch"):
            if args.schedule == "pcl":
                fraction = (epoch + len(training_losses) / len(train_loader)) / args.epochs
                rate = args.learning_rate * min(1, fraction * 4, (1 - fraction) * 4)
                for group in optimizer.param_groups:
                    group["lr"] = rate
            image, label = batch["img"].to(device), batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            first_loss = loss_function(model(image), label)
            first_loss.backward()
            if args.optimizer == "sam":
                optimizer.first_step(zero_grad=True)
                loss_function(model(image), label).backward()
                optimizer.second_step(zero_grad=True)
            else:
                optimizer.step()
            training_losses.append(first_loss.item())

        model.eval()
        val_labels, val_scores = [], []
        seed_all(args.seed)
        with torch.inference_mode():
            for batch in val_loader:
                scores = model(batch["img"].to(device)).softmax(dim=1)[:, 1]
                val_labels.extend(batch["label"].tolist())
                val_scores.extend(scores.cpu().tolist())
        result = {"epoch": epoch + 1, "learning_rate": rate,
                  "train_loss": sum(training_losses) / len(training_losses),
                  "val_auc": float(roc_auc_score(val_labels, val_scores))}
        history.append(result)
        print(json.dumps(result), flush=True)

        best = sorted(history, key=lambda row: (row["val_auc"], row["epoch"]), reverse=True)[:5]
        current = {"model": model.state_dict(), "architecture": args.architecture,
                   "image_size": args.image_size, "epoch": epoch + 1, "config": config}
        target = args.out / "checkpoints" / f"epoch-{epoch + 1:03d}.tar"
        if result in best:
            atomic_write(target, lambda path: torch.save(current, path))
        resume_state = {**current, "optimizer": base_optimizer.state_dict(), "history": history}
        atomic_write(args.out / "last.tar", lambda path: torch.save(resume_state, path))
        keep = {f"epoch-{row['epoch']:03d}.tar" for row in best}
        for stale in target.parent.glob("epoch-*.tar"):
            if stale.name not in keep:
                stale.unlink()
    best = sorted(history, key=lambda row: (row["val_auc"], row["epoch"]), reverse=True)[:5]
    selected_epoch = max(row["epoch"] for row in best)
    selected = args.out / "checkpoints" / f"epoch-{selected_epoch:03d}.tar"
    report = {"epochs": history, "best_five": best, "selected": str(selected.resolve())}
    write_json(args.out / "training.json", report)
    return report
