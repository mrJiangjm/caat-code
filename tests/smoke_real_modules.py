"""Optional full-module check using temporary synthetic checkpoints.

Run from sub_code: PYTHONPATH=. python tests/smoke_real_modules.py
Requires torchvision default ResNet18 weights in cache or network access.
"""
import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from backbone_models import build_ACT_model
from backbone_models.tactile_encoder import TactileEncoder
from backbone_models.contact_classifier import ContactCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--amp', action='store_true')
    options = parser.parse_args()
    device = torch.device(options.device)
    use_amp = options.amp
    amp_dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16
    torch.set_num_threads(2)
    torch.manual_seed(5)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        tactile_encoder = TactileEncoder()
        torch.save({'state_dict': tactile_encoder.state_dict()}, directory / 'tactile.pt')
        del tactile_encoder
        torch.save({'model': ContactCNN().state_dict(), 'args': {'image_size': 32}}, directory / 'contact.pt')
        args = SimpleNamespace(hidden_dim=512, dropout=0., nheads=8, dim_feedforward=128,
                               enc_layers=1, dec_layers=2, pre_norm=False,
                               num_queries=3, state_dim=7, camera_names=['front', 'wrist'],
                               backbone='resnet18', lr_backbone=0.0, masks=True, dilation=False,
                               tactile_ckpt=str(directory / 'tactile.pt'), contact_ckpt=str(directory / 'contact.pt'))
        model = build_ACT_model(args).to(device)
        qpos = torch.randn(1, 7, device=device)
        image = torch.randn(1, 2, 3, 64, 64, device=device)
        tactile = torch.rand(1, 2, 3, 32, 32, device=device)
        reference = torch.rand_like(tactile)
        action = torch.randn(1, 2, 7, device=device)
        model.train()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            result, _, latent = model(qpos, image, tactile, None, actions=action,
                                       is_pad=torch.tensor([[False, True]], device=device), tactile_reference=reference)
            loss = result.square().mean() + .001*(latent[0].square().mean() + latent[1].square().mean())
        loss.backward()
        assert result.shape == (1, 3, 7)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert model.input_proj_robot_state.weight.grad.abs().sum() > 0
        assert all(not p.requires_grad and p.grad is None for p in model.backbones.parameters())
        assert model.input_proj.weight.grad.abs().sum() > 0
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output, _, _ = model(qpos, image, tactile, None, tactile_reference=reference)
        assert torch.isfinite(output).all()
        print(f'Device={device}, autocast={use_amp}')
        print('REAL MODULE SMOKE PASSED: checkpoint load -> 2 ResNet cameras -> tactile ViT -> contact CNN -> CAAT -> ACT actions; training backward + inference.')
        print('Synthetic temporary weights only; no task performance claim.')


if __name__ == '__main__':
    main()
