"""Load the selected Gaussian-head checkpoints and turn a photo into a calorie estimate.

Mirrors vision.NutritionRegressor without importing the evaluation stack
(predictors.py pulls in the Codex client and OpenCV, which the web app does not need).
"""

import io
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform
from torch import nn

try:  # iPhone photos arrive as HEIC.
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ("calories_kcal", "protein_g", "carbs_g", "fat_g", "mass_g")
BACKBONES = {
    "resnet": "resnet152.a1_in1k",
    "swin": "swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
    "dino": "vit_base_patch16_dinov3.lvd1689m",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    checkpoint: Path
    # Quantile tuned on validation so at most 10% of meals are underestimated
    # (analysis/leakage/task_metric.py; docs/leakage-audit.md).
    quantile: float
    # Measured share of the 393 leak-free test meals underestimated at that quantile.
    test_underestimation: float


MODELS = {
    spec.key: spec
    for spec in (
        ModelSpec("dino", "DINOv3", ROOT / "runs/optuna-pilot/dino/trial-000/best.pt", 0.916, 0.137),
        ModelSpec("swin", "Swin V2", ROOT / "runs/optuna-pilot/swin/trial-003/best.pt", 0.917, 0.137),
        ModelSpec("resnet", "ResNet-152", ROOT / "runs/optuna-pilot/resnet/trial-003/best.pt", 0.936, 0.176),
    )
}
DEFAULT_MODEL = "dino"
Z95 = NormalDist().inv_cdf(0.975)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS is skipped: torch 2.15's MPS backend crashes on macOS 14 (MPSNDArray selector).
    return torch.device("cpu")


class Regressor(nn.Module):
    """Frozen timm encoder with one (mean, raw std) head per target."""

    def __init__(self, backbone: str, hidden_dim: int, dropout: float):
        super().__init__()
        self.backbone = timm.create_model(BACKBONES[backbone], pretrained=False, num_classes=0)
        features = self.backbone.num_features
        self.heads = nn.ModuleDict(
            {
                t: nn.Sequential(
                    nn.Linear(features, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2),
                )
                if hidden_dim
                else nn.Linear(features, 2)
                for t in TARGETS
            }
        )
        self.register_buffer("target_mean", torch.zeros(len(TARGETS)))
        self.register_buffer("target_std", torch.ones(len(TARGETS)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)
        return torch.stack([self.heads[t](features) for t in TARGETS], dim=1)


class Estimator:
    def __init__(self, spec: ModelSpec, device: torch.device):
        saved = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
        if saved.get("format_version") != 1:
            raise ValueError(f"Unsupported checkpoint format: {spec.checkpoint}")
        cfg = saved["train_config"]
        if cfg["loss"] != "gaussian_nll" or cfg.get("segmentation"):
            raise ValueError("Expected an unmasked Gaussian-head checkpoint")
        self.spec = spec
        self.epoch = saved["epoch"]
        self.min_std = cfg["gaussian_min_std"]
        self.model = Regressor(cfg["backbone"], cfg["hidden_dim"], cfg["dropout"])
        self.model.load_state_dict(saved["model"], strict=True)
        self.device = device
        self.model.to(device).eval()
        self.transform = create_transform(**saved["data_config"], is_training=False)

    @torch.inference_mode()
    def predict(self, data: bytes) -> dict:
        with Image.open(io.BytesIO(data)) as decoded:
            rgb = ImageOps.exif_transpose(decoded).convert("RGB")
        x = self.transform(rgb).unsqueeze(0).to(self.device)
        out = self.model(x)[0].float().cpu()
        scale, shift = self.model.target_std.cpu(), self.model.target_mean.cpu()
        mean = out[:, 0] * scale + shift
        std = (nn.functional.softplus(out[:, 1]) + self.min_std) * scale
        mu, sd = dict(zip(TARGETS, mean.tolist())), dict(zip(TARGETS, std.tolist()))
        z = NormalDist().inv_cdf(self.spec.quantile)
        kcal_mu, kcal_sd = mu["calories_kcal"], sd["calories_kcal"]
        return {
            "model": self.spec.label,
            "checkpoint_epoch": self.epoch,
            "quantile": self.spec.quantile,
            "test_underestimation": self.spec.test_underestimation,
            "log_kcal": max(0.0, kcal_mu + z * kcal_sd),
            "best_guess_kcal": max(0.0, kcal_mu),
            "range_95_kcal": [max(0.0, kcal_mu - Z95 * kcal_sd), max(0.0, kcal_mu + Z95 * kcal_sd)],
            "std_kcal": kcal_sd,
            "macros_g": {k[:-2]: max(0.0, mu[k]) for k in ("protein_g", "carbs_g", "fat_g")},
            "mass_g": max(0.0, mu["mass_g"]),
        }


class Registry:
    """Load each model on first use and keep it in memory."""

    def __init__(self):
        self.device = pick_device()
        self._loaded: dict[str, Estimator] = {}

    def get(self, key: str) -> Estimator:
        if key not in MODELS:
            raise KeyError(key)
        if key not in self._loaded:
            self._loaded[key] = Estimator(MODELS[key], self.device)
        return self._loaded[key]

    def available(self) -> list[dict]:
        return [
            {"key": s.key, "label": s.label, "ready": s.checkpoint.exists(), "default": s.key == DEFAULT_MODEL}
            for s in MODELS.values()
        ]


if __name__ == "__main__":  # Smoke test: python webapp/model.py PHOTO
    import json
    import sys

    reg = Registry()
    for key in MODELS:
        print(json.dumps(reg.get(key).predict(Path(sys.argv[1]).read_bytes()), indent=1))
    print("device:", reg.device)
