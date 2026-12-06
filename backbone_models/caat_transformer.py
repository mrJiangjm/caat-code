# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
CAAT: modality-specific readouts with fixed contact-aware scaling.

Memory layout: [latent, proprioception, visual tokens, tactile tokens].
The two conditioning tokens form the unscaled conditioning readout.
"""
import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from .transformer import TransformerEncoder, TransformerEncoderLayer


class CAATMultiheadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, dropout=0.0, image_contact_weight=0.3, tactile_contact_weight=0.7):
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        if not 0 <= image_contact_weight < tactile_contact_weight <= 1:
            raise ValueError("Require 0 <= image_contact_weight < tactile_contact_weight <= 1")
        self.register_buffer("image_contact_weight", torch.tensor(float(image_contact_weight)))
        self.register_buffer("tactile_contact_weight", torch.tensor(float(tactile_contact_weight)))
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x):
        seq_len, bs, _ = x.shape
        return x.contiguous().view(seq_len, bs, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

    def _restore(self, x, l_q, bs):
        return x.transpose(1, 2).contiguous().view(bs, l_q, self.embed_dim).transpose(0, 1)

    def _apply_masks(self, attn_weights, attn_mask, key_padding_mask, bs, l_q, l_k):
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.view(bs, self.num_heads, l_q, l_k)
            else:
                raise ValueError("attn_mask must be 2D or 3D")

            if attn_mask.dtype == torch.bool:
                attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))
            else:
                attn_weights = attn_weights + attn_mask

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.view(bs, 1, 1, l_k)
            if key_padding_mask.dtype == torch.bool:
                attn_weights = attn_weights.masked_fill(key_padding_mask, float("-inf"))
            else:
                attn_weights = attn_weights + key_padding_mask

        return attn_weights

    def _contact_gate(self, x_image, x_tactile, attached):
        if attached is None:
            raise ValueError("attached (binary contact state) is required for CAAT")

        bs = x_image.shape[1]
        attached = attached.to(device=x_image.device, dtype=x_image.dtype).view(1, bs, 1)
        if not torch.all((attached == 0) | (attached == 1)):
            raise ValueError("attached must contain binary contact states")
        image_contact = self.image_contact_weight
        tactile_contact = self.tactile_contact_weight
        image_weight = attached * image_contact + (1.0 - attached) * (1.0 - image_contact)
        tactile_weight = attached * tactile_contact + (1.0 - attached) * (1.0 - tactile_contact)
        return x_image * image_weight, x_tactile * tactile_weight, image_weight, tactile_weight

    def forward(self, query, key, value,
                attn_mask: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None,
                len_image_tokens: Optional[int] = None,
                len_tactile_tokens: Optional[int] = None,
                attached: Optional[Tensor] = None):
        l_q, bs, dim = query.shape
        l_k = key.shape[0]
        if dim != self.embed_dim:
            raise ValueError(f"query dim {dim} does not match embed_dim {self.embed_dim}")
        if key.shape[1] != bs or value.shape[1] != bs:
            raise ValueError("query, key, and value must have the same batch size")
        if key.shape[2] != self.embed_dim or value.shape[2] != self.embed_dim:
            raise ValueError(f"key/value dim must match embed_dim {self.embed_dim}")
        if key.shape != value.shape:
            raise ValueError("key and value must have the same shape")
        if len_image_tokens is None or len_tactile_tokens is None:
            raise ValueError("len_image_tokens and len_tactile_tokens are required")
        if len_image_tokens <= 0:
            raise ValueError("len_image_tokens must be positive")
        if len_tactile_tokens <= 0:
            raise ValueError("len_tactile_tokens must be positive")
        if l_k != 2 + len_image_tokens + len_tactile_tokens:
            raise ValueError(
                f"L_k must equal 2 + len_image_tokens + len_tactile_tokens, got "
                f"{l_k} vs {2 + len_image_tokens + len_tactile_tokens}"
            )

        q = self._shape(self.q_proj(query))
        k = self._shape(self.k_proj(key))
        v = self._shape(self.v_proj(value))

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_logits = self._apply_masks(attn_logits, attn_mask, key_padding_mask, bs, l_q, l_k)

        # Separate softmax for conditioning, vision, and touch (Method readouts).
        # An explicitly all-masked modality has zero readout and finite gradients.
        def modality_softmax(logits):
            empty = torch.isneginf(logits).all(dim=-1, keepdim=True)
            safe_logits = logits.masked_fill(empty, 0.0)
            return F.softmax(safe_logits, dim=-1).masked_fill(empty, 0.0)

        attn_weights_conditioning = modality_softmax(attn_logits[..., :2])
        v_conditioning = v[..., :2, :]
        visual_end = 2 + len_image_tokens
        attn_weights_image = modality_softmax(attn_logits[..., 2:visual_end])
        v_image = v[..., 2:visual_end, :]
        attn_weights_tactile = modality_softmax(attn_logits[..., visual_end:])
        v_tactile = v[..., -len_tactile_tokens:, :]

        attn_weights_conditioning = self.dropout(attn_weights_conditioning)
        attn_weights_image = self.dropout(attn_weights_image)
        attn_weights_tactile = self.dropout(attn_weights_tactile)

        attn_out_conditioning = torch.matmul(attn_weights_conditioning, v_conditioning)
        attn_out_image = torch.matmul(attn_weights_image, v_image)
        attn_out_tactile = torch.matmul(attn_weights_tactile, v_tactile)

        attn_out_conditioning = self._restore(attn_out_conditioning, l_q, bs)
        attn_out_image = self._restore(attn_out_image, l_q, bs)
        attn_out_tactile = self._restore(attn_out_tactile, l_q, bs)

        gated_image, gated_tactile, gate_score_image, gate_score_tactile = self._contact_gate(
            attn_out_image, attn_out_tactile, attached)

        gate_out = attn_out_conditioning + gated_image + gated_tactile
        final_output = self.out_proj(gate_out)
        return final_output, gate_score_image, gate_score_tactile


class CAATTransformer(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False, image_contact_weight=0.3, tactile_contact_weight=0.7):
        super().__init__()

        if num_encoder_layers < 1 or num_decoder_layers < 1:
            raise ValueError("CAAT requires at least one encoder and decoder layer")
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = CAATTransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                     dropout, activation, normalize_before,
                                                     image_contact_weight=image_contact_weight,
                                                     tactile_contact_weight=tactile_contact_weight)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = CAATTransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                               return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed, latent_input=None,
                tactile_input=None, additional_pos_embed=None, proprio_input=None,
                attached=None):
        if len(src.shape) == 4:
            bs, c, h, w = src.shape
            if c != self.d_model or h == 0 or w == 0:
                raise ValueError("Expected nonempty image features with d_model channels")
            if pos_embed.ndim != 4 or pos_embed.shape[1:] != (c, h, w) or pos_embed.shape[0] not in (1, bs):
                raise ValueError("pos_embed must match image features, with batch size 1 or B")
            if query_embed.ndim != 2 or query_embed.shape[0] == 0 or query_embed.shape[1] != c:
                raise ValueError("query_embed must have shape (num_actions, d_model)")
            src = src.flatten(2).permute(2, 0, 1)
            len_image_tokens = src.shape[0]
            pos_embed = pos_embed.expand(bs, -1, -1, -1).flatten(2).permute(2, 0, 1)
            query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)

            if tactile_input is None:
                raise ValueError("tactile_input is required for CAAT transformer image path")
            if (tactile_input.ndim != 3 or tactile_input.shape[0] != bs or
                    tactile_input.shape[1] == 0 or tactile_input.shape[2] != c):
                raise ValueError("tactile_input must have shape (B, nonempty L_t, d_model)")
            tactile_input = tactile_input.permute(1, 0, 2)
            len_tactile_tokens = tactile_input.shape[0]

            tactile_pos_embed = torch.zeros(len_tactile_tokens, bs, c, device=src.device, dtype=src.dtype)
            if additional_pos_embed is None:
                latent_pos_embed = torch.zeros(2, bs, c, device=src.device, dtype=src.dtype)
            else:
                if additional_pos_embed.shape != (2, c):
                    raise ValueError("additional_pos_embed must have shape (2, d_model)")
                latent_pos_embed = additional_pos_embed.unsqueeze(1).repeat(1, bs, 1)
            pos_embed = torch.cat([latent_pos_embed, pos_embed, tactile_pos_embed], axis=0)

            if latent_input is None or proprio_input is None:
                raise ValueError("CAAT ACT requires latent and proprioceptive conditioning")
            if latent_input.shape != (bs, c) or proprio_input.shape != (bs, c):
                raise ValueError("latent_input and proprio_input must have shape (B, d_model)")
            conditioning = torch.stack([latent_input, proprio_input], dim=0)
            src = torch.cat([conditioning, src, tactile_input], axis=0)
        else:
            raise ValueError("Expected image feature maps of shape (B, D, H, W)")

        if mask is not None:
            if mask.shape != (bs, src.shape[0]):
                raise ValueError("mask must have shape (B, total_memory_tokens)")
            fully_masked = mask.all(dim=1) if mask.dtype == torch.bool else torch.isneginf(mask).all(dim=1)
            if fully_masked.any():
                raise ValueError("Each sample must have at least one visible memory token")
        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hs, gate_scores = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                                       pos=pos_embed, query_pos=query_embed,
                                       len_image_tokens=len_image_tokens,
                                       len_tactile_tokens=len_tactile_tokens,
                                       attached=attached)
        hs = hs.transpose(1, 2)
        return hs, gate_scores


class CAATTransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None,
                len_image_tokens: Optional[int] = None,
                len_tactile_tokens: Optional[int] = None,
                attached: Optional[Tensor] = None):
        output = tgt

        intermediate = []
        gate_scores = []

        for layer in self.layers:
            output, gate_score_image, gate_score_tactile = layer(
                output, memory, tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos, query_pos=query_pos,
                len_image_tokens=len_image_tokens,
                len_tactile_tokens=len_tactile_tokens,
                attached=attached)
            gate_scores.append((gate_score_image, gate_score_tactile))
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate), gate_scores

        return output.unsqueeze(0), gate_scores


class CAATTransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False, image_contact_weight=0.3, tactile_contact_weight=0.7):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = CAATMultiheadAttention(d_model, nhead, dropout=dropout,
                                                      image_contact_weight=image_contact_weight,
                                                     tactile_contact_weight=tactile_contact_weight)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None,
                     len_image_tokens: Optional[int] = None,
                     len_tactile_tokens: Optional[int] = None,
                     attached: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2, gate_score_image, gate_score_tactile = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory, attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            len_image_tokens=len_image_tokens,
            len_tactile_tokens=len_tactile_tokens,
            attached=attached)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt, gate_score_image, gate_score_tactile

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None,
                    len_image_tokens: Optional[int] = None,
                    len_tactile_tokens: Optional[int] = None,
                    attached: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2, gate_score_image, gate_score_tactile = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory, attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            len_image_tokens=len_image_tokens,
            len_tactile_tokens=len_tactile_tokens,
            attached=attached)
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt, gate_score_image, gate_score_tactile

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None,
                len_image_tokens: Optional[int] = None,
                len_tactile_tokens: Optional[int] = None,
                attached: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask,
                                    pos, query_pos, len_image_tokens,
                                    len_tactile_tokens, attached)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask,
                                 pos, query_pos, len_image_tokens,
                                 len_tactile_tokens, attached)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_caat_transformer(args):
    return CAATTransformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
        image_contact_weight=getattr(args, "image_contact_weight", 0.3),
        tactile_contact_weight=getattr(args, "tactile_contact_weight", 0.7),
    )


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
