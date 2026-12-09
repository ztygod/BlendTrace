import json
from pathlib import Path


FF_TEST_REAL = 140
FF_TEST_FAKE = 560


def benchmark_status(directory):
    expected = FF_TEST_REAL + FF_TEST_FAKE
    info = {"dataset": "FaceForensics++", "compression": "c23",
            "expected": expected, "real": FF_TEST_REAL, "fake": FF_TEST_FAKE}
    try:
        metrics = json.loads((directory / "metrics.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        metrics = None
    if (metrics and metrics.get("dataset") == "FF" and metrics.get("real") == FF_TEST_REAL
            and metrics.get("fake") == FF_TEST_FAKE and metrics.get("n_frames") == 32
            and Path(metrics.get("checkpoint", "")).name == "FFc23.tar"):
        errors = metrics.get("statuses", {}).get("read_error", 0)
        if errors:
            return {**info, "status": "incomplete", "scored": expected - errors, "read_errors": errors}
        return {**info, "status": "complete", "scored": expected,
                "auc": metrics["auc"], "ap": metrics["ap"], "by_method": metrics.get("by_method", {}),
                "statuses": metrics.get("statuses", {})}
    if metrics:
        return {**info, "status": "unverified", "scored": 0}
    scored = max((sum(1 for _ in group.glob("*.json"))
                  for group in (directory / ".scores").glob("*") if group.is_dir()), default=0)
    return {**info, "status": "partial" if scored else "pending", "scored": min(scored, expected)}
