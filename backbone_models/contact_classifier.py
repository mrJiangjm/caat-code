import torch
import torch.nn as nn
import torch.nn.functional as F


class ContactCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.cnn(x)
        return self.mlp(x).squeeze(-1)


class FrozenContactDetector(nn.Module):

    def __init__(self, ckpt_path):
        super().__init__()
        if ckpt_path is None:
            raise ValueError("contact_ckpt is required")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model = ContactCNN()
        self.model.load_state_dict(ckpt["model"])
        self.image_size = int(ckpt.get("args", {}).get("image_size", 128))
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    def _to_gray(self, tactile):
        """Inputs follow the original sensor pipeline: grayscale or BGR in [0, 1]."""
        channels = tactile.shape[1]
        if channels == 1:
            return tactile
        if channels == 3:
            return (
                tactile[:, 0:1] * 0.114
                + tactile[:, 1:2] * 0.587
                + tactile[:, 2:3] * 0.299
            )
        raise ValueError(f"Expected tactile images with 1 or 3 channels, got {channels}")

    def forward(self, tactile, tactile_reference=None):
        if tactile.dim() != 5:
            raise ValueError(f"Expected tactile shape (B, N_t, C, H, W), got {tactile.shape}")

        bs, num_tactile, channels, height, width = tactile.shape
        if tactile_reference is None or tactile_reference.shape != tactile.shape:
            raise ValueError("A matching non-contact tactile reference is required")
        tactile = tactile.reshape(bs * num_tactile, channels, height, width)
        gray = self._to_gray(tactile)

        gray = F.interpolate(
            gray,
            size=(self.image_size, self.image_size),
            mode="area",
        )
        tactile_reference = tactile_reference.reshape(bs * num_tactile, channels, height, width)
        references = F.interpolate(self._to_gray(tactile_reference),
                                   size=(self.image_size, self.image_size), mode="area")
        # Contact is inferred from the magnitude of the deformation relative
        # to the non-contact reference, as defined in the paper.
        diff = (gray - references).abs()

        with torch.no_grad():
            probabilities = torch.sigmoid(self.model(diff))
        contacts = (probabilities > 0.5).to(dtype=tactile.dtype)
        return contacts.view(bs, num_tactile)
