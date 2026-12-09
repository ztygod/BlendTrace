"""Experiment settings and reported reference scores for SBI, CVPR 2022."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    source: str = "FF"
    architecture: str = "efficientnet-b4"
    generation: str = "sbi"
    optimizer: str = "sam"
    ablation: str = "none"


RECIPES = {
    "sbi": Recipe(),
    "xception-bi": Recipe(architecture="xception", generation="bi", optimizer="adam"),
    "xception-sbi": Recipe(architecture="xception", optimizer="adam"),
    "resnet34-i2g": Recipe(architecture="resnet34", generation="i2g", optimizer="adam"),
    "resnet34-sbi": Recipe(architecture="resnet34", optimizer="adam"),
    **{name: Recipe(ablation=name) for name in (
        "no-source", "no-target", "no-source-target", "no-resize-translation"
    )},
    **{f"sbi-{source.lower()}": Recipe(source=source) for source in ("CDF", "DFDCP", "FFIW")},
    **{f"sbi-{architecture}": Recipe(architecture=architecture) for architecture in (
        "resnet50", "resnet152", "xception", "efficientnet-b1"
    )},
    **{name: Recipe(generation=name) for name in ("bi", "bi20", "sbi-bi", "bi-st", "supervised")},
}


@dataclass(frozen=True)
class Table:
    title: str
    datasets: tuple
    rows: dict
    average: bool = False
    ap: tuple = ()


CROSS_DATASETS = ("CDF", "DFD", "DFDC", "DFDCP", "FFIW")
MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FF")
ABLATION_DATASETS = ("FF", "CDF", "DFDCP", "FFIW")
SBI_CROSS_DATASETS = (93.18, 97.56, 72.42, 86.15, 84.83)
SBI_MANIPULATIONS = (99.99, 99.88, 99.91, 98.79, 99.64)
SBI_ABLATION = (99.64, 93.18, 86.15, 84.83)
OFFICIAL_RAW = dict(zip(CROSS_DATASETS, (93.82, 97.87, 73.01, 85.70, 84.52), strict=True))
OFFICIAL_RAW_SHA256 = "e477fc1789f8c1d2147cffe86a47eb37a24adedae10b106b7d47c1eeb73777e2"
TRAIN_COUNTS = {"FF": 720, "CDF": 622, "DFDCP": 737, "FFIW": 7090}

TABLES = {
    "1": Table("Cross-dataset evaluation", CROSS_DATASETS, {"sbi": SBI_CROSS_DATASETS}),
    "2": Table("Cross-manipulation evaluation", MANIPULATIONS, {"sbi": SBI_MANIPULATIONS}),
    "3": Table("Xception with BI and SBI", MANIPULATIONS, {
        "xception-bi": (98.95, 97.86, 89.29, 97.29, 95.85),
        "xception-sbi": (99.99, 99.90, 98.79, 98.20, 99.22),
    }),
    "4": Table("ResNet-34 with I2G and SBI", ("CDF", "DFDC", "DFDCP"), {
        "resnet34-i2g": (78.18, 51.72, 69.93, 66.61),
        "resnet34-sbi": (87.04, 66.41, 82.16, 78.54),
    }, average=True),
    "5": Table("Source-target generator ablations", ABLATION_DATASETS, {
        "no-source": (98.58, 93.59, 78.06, 61.11, 82.84),
        "no-target": (99.35, 76.61, 84.36, 82.87, 85.67),
        "no-source-target": (89.18, 70.68, 85.16, 88.31, 83.33),
        "no-resize-translation": (99.58, 85.28, 81.04, 74.69, 85.15),
        "sbi": (*SBI_ABLATION, 90.95),
    }, average=True),
    "6": Table("Training dataset ablations", ABLATION_DATASETS, {
        "sbi": (*SBI_ABLATION, 90.95),
        "sbi-cdf": (98.10, 93.74, 81.10, 77.82, 87.69),
        "sbi-dfdcp": (98.76, 90.79, 88.70, 81.31, 89.89),
        "sbi-ffiw": (99.72, 95.57, 78.91, 88.07, 90.57),
    }, average=True),
    "7": Table("Backbone ablations", ABLATION_DATASETS, {
        "sbi-resnet50": (97.77, 90.66, 82.88, 79.30, 87.65),
        "sbi-resnet152": (98.33, 90.71, 85.01, 76.43, 87.62),
        "sbi-xception": (99.26, 90.27, 78.85, 76.72, 86.28),
        "sbi-efficientnet-b1": (99.10, 91.16, 84.58, 80.23, 88.77),
        "sbi": (*SBI_ABLATION, 90.95),
    }, average=True),
    "8": Table("BI and SBI supplementary comparisons", CROSS_DATASETS, {
        "bi": (69.40, 97.50, 66.55, 68.71, 85.69),
        "bi20": (71.44, 97.27, 65.27, 68.80, 85.35),
        "sbi-bi": (89.36, 98.34, 71.87, 82.92, 85.53),
        "bi-st": (78.99, 99.04, 71.98, 74.25, 83.14),
        "sbi": SBI_CROSS_DATASETS,
    }),
    "9": Table("Supplementary ROC-AUC and AP",
               (*MANIPULATIONS, "DFD", "FSh", "DF1.0", "CDF", "DFDC", "DFDCP", "FFIW"), {
                   "sbi": (*SBI_MANIPULATIONS, 97.56, 98.27, 83.14, 93.18, 72.42, 86.15, 84.83),
               }, ap=(99.99, 99.89, 99.91, 98.77, 99.92, 97.70, 98.24, 85.06, 96.35, 75.17, 85.51, 84.30)),
}

GROUPS = (*TABLES, "figures", "limitations")
