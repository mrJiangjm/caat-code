import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from typing import List, Optional, Tuple, Union


class PreNorm(nn.Module):

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class FeedForward(nn.Module):

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):

    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Identity() if heads == 1 and dim_head == dim else nn.Linear(inner_dim, dim)

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [
            t.view(b, n, self.heads, -1).transpose(1, 2)
            for t in qkv
        ]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):

    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head)),
                PreNorm(dim, FeedForward(dim, mlp_dim)),
            ]))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class ViTEncoder(nn.Module):

    def __init__(self, image_size: Union[Tuple[int, int], int] = 256,
                 patch_size: Union[Tuple[int, int], int] = 8,
                 dim: int = 512, depth: int = 8, heads: int = 8,
                 mlp_dim: int = 2048, channels: int = 3,
                 dim_head: int = 64) -> None:
        super().__init__()
        image_height, image_width = image_size if isinstance(image_size, tuple) else (image_size, image_size)
        patch_height, patch_width = patch_size if isinstance(patch_size, tuple) else (patch_size, patch_size)

        if min(image_height, image_width, patch_height, patch_width) <= 0:
            raise ValueError("Image and patch dimensions must be positive")
        if image_height % patch_height != 0 or image_width % patch_width != 0:
            raise ValueError("Image dimensions must be divisible by patch size")

        self.image_size = (image_height, image_width)
        self.patch_grid = (image_height // patch_height, image_width // patch_width)
        self.num_patches = self.patch_grid[0] * self.patch_grid[1]

        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c'),
        )
        self.en_pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches, dim), requires_grad=False)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)

    def forward(self, img: torch.FloatTensor) -> torch.FloatTensor:
        if img.shape[-2:] != self.image_size:
            img = F.interpolate(img, size=self.image_size, mode="bilinear", align_corners=False)
        x = self.to_patch_embedding(img)
        x = x + self.en_pos_embedding.to(device=x.device, dtype=x.dtype)
        return self.transformer(x)


class TactileEncoder(nn.Module):
    """Frozen pretrained ViT. Returns patch tokens and None for ACT compatibility."""

    def __init__(self, image_size: int = 256, patch_size: int = 8,
                 dim: int = 512, depth: int = 8, heads: int = 8,
                 mlp_dim: int = 2048, channels: int = 3,
                 dim_head: int = 64, token_pool_size: int = 16,
                 path: Optional[str] = None, ignore_keys: Optional[List[str]] = None,
                 **unused_kwargs) -> None:
        super().__init__()
        self.automatic_optimization = False
        self.path = path
        self.ignore_keys = ignore_keys or []
        self.token_pool_size = token_pool_size

        self.encoder = ViTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            channels=channels,
            dim_head=dim_head,
        )
        self.tactile_proj = nn.Identity()
        if path is not None:
            self.init_from_ckpt(path, ignore_keys)
        self.freeze_vit_encoder()

    def freeze_vit_encoder(self):
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.FloatTensor) -> Tuple[torch.FloatTensor, Optional[torch.FloatTensor]]:
        tokens = self.encoder(x)
        tokens = self._pool_tokens(tokens)
        tokens = self.tactile_proj(tokens)
        return tokens, None

    def _pool_tokens(self, tokens):
        if self.token_pool_size is None or self.token_pool_size <= 0:
            return tokens

        bs, num_tokens, dim = tokens.shape
        grid_h, grid_w = self.encoder.patch_grid
        if grid_h * grid_w != num_tokens:
            raise ValueError("Token sequence does not match the tactile patch grid")
        tokens = tokens.transpose(1, 2).contiguous().view(bs, dim, grid_h, grid_w)
        tokens = F.adaptive_avg_pool2d(tokens, (self.token_pool_size, self.token_pool_size))
        return tokens.flatten(2).transpose(1, 2).contiguous()

    def init_from_ckpt(self, path: str, ignore_keys: Optional[List[str]] = None):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in sd:
            sd = sd["state_dict"]

        ignore_keys = ignore_keys or []
        for k in list(sd.keys()):
            for ik in ignore_keys:
                if k.startswith(ik):
                    del sd[k]
                    break

        sd = self._extract_encoder_state_dict(sd)
        current_sd = self.state_dict()
        load_sd = {}
        skipped = []
        for k, v in sd.items():
            if k in current_sd and current_sd[k].shape == v.shape:
                load_sd[k] = v
            else:
                skipped.append(k)

        missing_encoder = [k for k in current_sd if k.startswith("encoder.") and k not in load_sd]
        if missing_encoder:
            raise ValueError(f"Checkpoint is incompatible with the tactile ViT: {missing_encoder[:5]}")
        missing, unexpected = self.load_state_dict(load_sd, strict=False)
        print(f"Restored encoder weights from {path}")
        print(f"Loaded keys: {len(load_sd)}")
        if len(skipped) > 0:
            print(f"Skipped keys: {len(skipped)}")
        if len(missing) > 0:
            print("Missing keys:", missing)
        if len(unexpected) > 0:
            print("Unexpected keys:", unexpected)

    def _extract_encoder_state_dict(self, sd):
        encoder_sd = {}
        prefixes = [
            "encoder.",
            "model.encoder.",
            "first_stage_model.encoder.",
            "module.encoder.",
            "module.model.encoder.",
            "module.first_stage_model.encoder.",
        ]

        for k, v in sd.items():
            for prefix in prefixes:
                if k.startswith(prefix):
                    new_key = "encoder." + k[len(prefix):]
                    encoder_sd[new_key] = v
                    break

        if len(encoder_sd) > 0:
            return encoder_sd
        return sd
