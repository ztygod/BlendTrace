import torch
from torch import nn


class Detector(nn.Module):
    """The net prefix and two logits match the authors' SBI checkpoints."""

    def __init__(self, architecture="efficientnet-b4", pretrained=False):
        super().__init__()
        self.architecture = architecture
        if architecture.startswith("efficientnet-"):
            from efficientnet_pytorch import EfficientNet

            if pretrained:
                self.net = EfficientNet.from_pretrained(architecture, advprop=True, num_classes=2)
            else:
                self.net = EfficientNet.from_name(architecture, num_classes=2)
        elif architecture.startswith("resnet"):
            from torchvision import models

            factory = getattr(models, architecture)
            weights = models.get_model_weights(factory).IMAGENET1K_V1 if pretrained else None
            self.net = factory(weights=weights)
            self.net.fc = nn.Linear(self.net.fc.in_features, 2)
        elif architecture == "xception":
            import timm

            self.net = timm.create_model("legacy_xception", pretrained=pretrained, num_classes=2)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

    def forward(self, x):
        return self.net(x)

    def feature_layer(self):
        if self.architecture.startswith("efficientnet-"):
            return self.net._fc
        if self.architecture.startswith("resnet"):
            return self.net.fc
        return self.net.get_classifier()

    def cam_layer(self):
        if self.architecture.startswith("efficientnet-"):
            return self.net._conv_head
        if self.architecture.startswith("resnet"):
            return self.net.layer4[-1]
        return self.net.act4


def load_detector(checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Detector(state.get("architecture", "efficientnet-b4"))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), int(state.get("image_size", 380))
