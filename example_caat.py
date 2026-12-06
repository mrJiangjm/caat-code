"""Run CAAT on synthetic encoded observations; no checkpoints or datasets needed.

This checks the fusion interface only, not task performance. For real images,
use build_ACT_model with pretrained tactile/contact weights (see README).
"""
import torch
from backbone_models.caat_transformer import CAATTransformer


def main():
    torch.manual_seed(0)
    model = CAATTransformer(d_model=32, nhead=4, num_encoder_layers=2,
                            num_decoder_layers=2, dim_feedforward=64, dropout=0)
    model.eval()
    with torch.no_grad():
        actions, weights = model(
            src=torch.randn(2, 32, 4, 4), mask=None,
            query_embed=torch.randn(10, 32), pos_embed=torch.zeros(1, 32, 4, 4),
            latent_input=torch.zeros(2, 32), proprio_input=torch.randn(2, 32),
            tactile_input=torch.randn(2, 8, 32),
            attached=torch.tensor([[0.], [1.]]),
        )
    print('Decoded action features:', tuple(actions.shape))
    print('Visual weights (non-contact, contact):', weights[-1][0].flatten().tolist())
    print('Tactile weights (non-contact, contact):', weights[-1][1].flatten().tolist())


if __name__ == '__main__':
    main()
