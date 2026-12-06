# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
ACT integration template for CAAT.
"""
import torch
from torch import nn
from .backbone import build_backbone
from .contact_classifier import FrozenContactDetector
from .caat_transformer import build_caat_transformer
from .tactile_encoder import TactileEncoder
from .transformer import TransformerEncoder, TransformerEncoderLayer

import numpy as np



def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = torch.randn_like(std)
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE(nn.Module):
    """Predict an action chunk using CAAT and an ACT conditional VAE."""
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names,
                 tactile_ckpt=None, contact_ckpt=None,
                 tactile_token_similarity_threshold=0.99):
        """Use pretrained tactile/contact encoders and a CAAT action decoder.

        state_dim is the robot state/action dimension; num_queries is the
        predicted action chunk length. camera_names defines the camera order.
        """
        super().__init__()
        if state_dim <= 0 or num_queries <= 0:
            raise ValueError("state_dim and num_queries must be positive")
        if not camera_names:
            raise ValueError("At least one camera name is required")
        self.state_dim = state_dim
        self.num_queries = num_queries
        self.camera_names = list(camera_names)
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is None or len(backbones) != 1:
            raise ValueError("This ACT template expects one shared visual backbone")
        self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
        self.backbones = nn.ModuleList(backbones)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
        if not -1 <= tactile_token_similarity_threshold <= 1:
            raise ValueError("Similarity threshold must be in [-1, 1]")
        self.tactile_token_similarity_threshold = tactile_token_similarity_threshold
        if tactile_ckpt is None:
            raise ValueError("tactile_ckpt must point to pretrained tactile ViT weights")
        self.tactile_encoder = TactileEncoder(dim=hidden_dim, path=tactile_ckpt)
        self.contact_detector = FrozenContactDetector(contact_ckpt)

        # encoder extra parameters
        self.latent_dim = 32
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent

    def forward(self, qpos, image, tactile, env_state, actions=None, is_pad=None,
                tactile_reference=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        if qpos.ndim != 2 or qpos.shape[1] != self.state_dim:
            raise ValueError(f"Expected qpos shape (B, {self.state_dim})")
        bs = qpos.shape[0]
        if image.ndim != 5 or image.shape[:3] != (bs, len(self.camera_names), 3):
            raise ValueError("Expected image shape (B, len(camera_names), 3, H, W)")
        if tactile is None or tactile.ndim != 5 or tactile.shape[0] != bs or tactile.shape[1] == 0:
            raise ValueError("Expected nonempty tactile shape (B, N_fingers, C, H, W)")
        if actions is not None:
            if (actions.ndim != 3 or actions.shape[0] != bs or
                    actions.shape[2] != self.state_dim or not 0 < actions.shape[1] <= self.num_queries):
                raise ValueError("Expected actions shape (B, 1..num_queries, state_dim)")
            if is_pad is not None and (is_pad.shape != actions.shape[:2] or is_pad.dtype != torch.bool):
                raise ValueError("is_pad must be a boolean tensor matching actions.shape[:2]")
        is_training = actions is not None
        ### Obtain latent z from action sequence
        if is_training:
            # project action sequence to embedding dim, and concat with a CLS token
            action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
            qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
            qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
            cls_embed = self.cls_embed.weight # (1, hidden_dim)
            cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+2, hidden_dim)
            encoder_input = encoder_input.permute(1, 0, 2) # (seq+2, bs, hidden_dim)
            # do not mask cls token
            if is_pad is None:
                is_pad = torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
            cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
            is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+2)
            # obtain position embedding
            pos_embed = self.pos_table[:, :encoder_input.shape[0]].detach()
            pos_embed = pos_embed.permute(1, 0, 2)  # (seq+2, 1, hidden_dim)
            # query model
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
            encoder_output = encoder_output[0] # take cls output only
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = None
            latent_sample = qpos.new_zeros(bs, self.latent_dim)
            latent_input = self.latent_out_proj(latent_sample)

        if tactile is None:
            raise ValueError("tactile input is required for CAAT")
        tactile_tokens, attached = self.encode_tactile(tactile, tactile_reference)
        # Image observation features and position embeddings
        all_cam_features = []
        all_cam_pos = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[0](image[:, cam_id]) # shared visual backbone
            features = features[-1] # final visual feature map
            pos = pos[-1]
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        # fold camera dimension into width dimension
        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        hs, _ = self.transformer(src, None, self.query_embed.weight, pos,
                                           latent_input, tactile_tokens,
                                           self.additional_pos_embed.weight,
                                           attached=attached,
                                           proprio_input=self.input_proj_robot_state(qpos))
        hs = hs[-1]  # final decoder layer
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar]

    def encode_tactile(self, tactile, tactile_reference=None):
        """Method DTM: encode raw T_t and T_0, keep patches with cosine < rho.

        This is token multiplication, as defined in Method, rather than
        removing tokens from the attention softmax with a key-padding mask.
        """
        if tactile.dim() != 5:
            raise ValueError("Expected tactile shape (B, N_t, C, H, W)")
        if tactile_reference is None or tactile_reference.shape != tactile.shape:
            raise ValueError("DTM requires a non-contact reference matching tactile.shape")
        bs, num_tactile, c, h, w = tactile.shape
        attached = self.contact_detector(tactile, tactile_reference).amax(dim=1, keepdim=True)
        current = tactile.reshape(bs * num_tactile, c, h, w)
        reference = tactile_reference.reshape(bs * num_tactile, c, h, w)
        with torch.no_grad():
            tactile_tokens, _ = self.tactile_encoder(current)
            reference_tokens, _ = self.tactile_encoder(reference)
            # Compare in float32 even under autocast; eps can underflow in float16.
            similarity = torch.nn.functional.cosine_similarity(
                tactile_tokens.float(), reference_tokens.float(), dim=-1)
            active = similarity < self.tactile_token_similarity_threshold
        tactile_tokens = tactile_tokens.masked_fill(~active.unsqueeze(-1), 0.0)
        return tactile_tokens.reshape(bs, -1, tactile_tokens.shape[-1]), attached


def build_encoder(args):
    d_model = args.hidden_dim # 256
    dropout = args.dropout # 0.1
    nhead = args.nheads # 8
    dim_feedforward = args.dim_feedforward # 2048
    num_encoder_layers = args.enc_layers
    normalize_before = args.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


def build(args):
    state_dim = getattr(args, "state_dim", 14)

    backbones = []
    backbone = build_backbone(args)
    backbones.append(backbone)

    transformer = build_caat_transformer(args)

    encoder = build_encoder(args)

    model = DETRVAE(
        backbones,
        transformer,
        encoder,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        tactile_ckpt=getattr(args, "tactile_ckpt", None),
        contact_ckpt=getattr(args, "contact_ckpt", None),
        tactile_token_similarity_threshold=getattr(args, "tactile_token_similarity_threshold", 0.99),
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model
