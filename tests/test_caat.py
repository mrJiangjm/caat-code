"""Numerical checks of CAAT's Method and its ACT integration (CPU, no weights)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from backbone_models.backbone import build_backbone
from torchvision.models import resnet18
from backbone_models.caat_transformer import CAATMultiheadAttention, CAATTransformer
from backbone_models.contact_classifier import ContactCNN, FrozenContactDetector
from backbone_models.detr_vae import DETRVAE
from backbone_models.tactile_encoder import TactileEncoder, FeedForward
from backbone_models.transformer import TransformerEncoder, TransformerEncoderLayer


class TinyTactileEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, x):
        return x.flatten(2).transpose(1, 2), None


class TinyContactDetector(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, tactile, reference):
        return ((tactile - reference).abs().mean((2, 3, 4)) > 0).float()


class TinyBackbone(nn.Module):
    num_channels = 4

    def forward(self, x):
        features = torch.cat([x, x[:, :1]], dim=1)
        return [features], [torch.zeros_like(features)]


def make_model():
    transformer = CAATTransformer(d_model=4, nhead=1, num_encoder_layers=1,
                                  num_decoder_layers=2, dim_feedforward=8,
                                  dropout=0, return_intermediate_dec=True)
    encoder = TransformerEncoder(TransformerEncoderLayer(4, 1, 8, dropout=0), 1)
    with patch('backbone_models.detr_vae.TactileEncoder', TinyTactileEncoder), \
         patch('backbone_models.detr_vae.FrozenContactDetector', TinyContactDetector):
        return DETRVAE([TinyBackbone()], transformer, encoder, 3, 3, ['front'],
                       tactile_ckpt='synthetic-test-only', contact_ckpt='synthetic-test-only',
                       tactile_token_similarity_threshold=0.99)


class CAATTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_visual_backbone_freeze_default_and_finetuning(self):
        # Exercise the actual ResNet without downloading pretrained weights.
        def local_resnet(**kwargs):
            kwargs['weights'] = None
            return resnet18(**kwargs)

        for learning_rate in (None, 0.0, 1e-5):
            with self.subTest(lr_backbone=learning_rate):
                args = SimpleNamespace(hidden_dim=8, masks=False, backbone='resnet18', dilation=False)
                if learning_rate is not None:
                    args.lr_backbone = learning_rate
                with patch('backbone_models.backbone.torchvision.models.resnet18', side_effect=local_resnet):
                    backbone = build_backbone(args)
                projection = nn.Conv2d(backbone.num_channels, 8, kernel_size=1)
                trainable = learning_rate is not None and learning_rate > 0
                self.assertTrue(all(p.requires_grad == trainable for p in backbone.parameters()))
                before = backbone[0].body.conv1.weight.detach().clone()
                optimizer = torch.optim.SGD([p for p in list(backbone.parameters()) + list(projection.parameters())
                                             if p.requires_grad], lr=.01)
                features, _ = backbone(torch.randn(2, 3, 32, 32))
                projection(features[-1]).square().mean().backward()
                self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
                if trainable:
                    self.assertGreater(backbone[0].body.conv1.weight.grad.abs().sum().item(), 0)
                else:
                    self.assertTrue(all(p.grad is None for p in backbone.parameters()))
                optimizer.step()
                if not trainable:
                    torch.testing.assert_close(backbone[0].body.conv1.weight, before, rtol=0, atol=0)

    def test_separate_softmax_and_contact_scaling(self):
        # Zero logits -> independent means, regardless of modality token count.
        attention = CAATMultiheadAttention(2, 1, dropout=0)
        with torch.no_grad():
            attention.q_proj.weight.zero_()
            attention.q_proj.bias.zero_()
            for projection in (attention.v_proj, attention.out_proj):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        memory = torch.tensor([[1., 1.], [3., 3.], [10., 10.], [20., 20.],
                               [30., 30.], [100., 100.]]).unsqueeze(1).repeat(1, 2, 1)
        output, visual, tactile = attention(torch.zeros(1, 2, 2), memory, memory,
                                            len_image_tokens=3, len_tactile_tokens=1,
                                            attached=torch.tensor([[0.], [1.]]))
        expected = torch.tensor([[[2 + .7*20 + .3*100]*2,
                                  [2 + .3*20 + .7*100]*2]])
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(visual.flatten(), torch.tensor([.7, .3]))
        torch.testing.assert_close(tactile.flatten(), torch.tensor([.3, .7]))

    def test_optional_all_masked_modality_has_finite_gradients(self):
        attention = CAATMultiheadAttention(4, 1)
        memory = torch.randn(5, 2, 4, requires_grad=True)
        mask = torch.zeros(2, 5, dtype=torch.bool)
        mask[:, -2:] = True
        output, _, _ = attention(torch.randn(3, 2, 4), memory, memory,
                                 key_padding_mask=mask, len_image_tokens=1,
                                 len_tactile_tokens=2, attached=torch.ones(2, 1))
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(memory.grad).all())

    def test_dtm_zeroes_unchanged_tokens_and_keeps_changed_tokens(self):
        model = make_model()
        reference = torch.tensor([1., 0., 0., 0.]).view(1, 1, 4, 1, 1).expand(1, 2, 4, 1, 2).clone()
        current = reference.clone()
        current[0, 1, :, 0, 1] = torch.tensor([0., 1., 0., 0.])
        tokens, contact = model.encode_tactile(current, reference)
        expected = torch.zeros(1, 4, 4)
        expected[0, 3, 1] = 1
        torch.testing.assert_close(tokens, expected)
        torch.testing.assert_close(contact, torch.ones(1, 1))
        with self.assertRaises(ValueError):
            model.encode_tactile(current)

    def test_contact_threshold_and_frozen_detector(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'contact.pt'
            cnn = ContactCNN()
            with torch.no_grad():
                for parameter in cnn.parameters():
                    parameter.zero_()
            torch.save({'model': cnn.state_dict(), 'args': {'image_size': 16}}, path)
            detector = FrozenContactDetector(path)
            detector.train()
            self.assertFalse(detector.training)
            self.assertFalse(any(p.requires_grad for p in detector.parameters()))
            tactile = torch.zeros(2, 2, 3, 16, 16)
            # logit=0 gives p=0.5; the Method's strict > must return no contact.
            torch.testing.assert_close(detector(tactile, tactile), torch.zeros(2, 2))
            with torch.no_grad():
                detector.model.mlp[-1].bias.fill_(1)
            torch.testing.assert_close(detector(tactile, tactile), torch.ones(2, 2))

    def test_act_training_inference_and_proprioception(self):
        model = make_model()
        qpos = torch.randn(2, 3, requires_grad=True)
        image = torch.randn(2, 1, 3, 2, 2)
        tactile = torch.randn(2, 2, 4, 1, 2)
        reference = tactile.clone()  # all DTM tokens become zero
        actions = torch.randn(2, 3, 3)
        action, pad, (mu, logvar) = model(qpos, image, tactile, None, actions,
                                         tactile_reference=reference)
        self.assertEqual(action.shape, (2, 3, 3))
        self.assertEqual(pad.shape, (2, 3, 1))
        loss = action.square().mean() + .001 * (mu.square() + logvar.square()).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(qpos.grad).all())
        self.assertGreater(model.input_proj_robot_state.weight.grad.abs().sum().item(), 0)
        model.eval()
        with torch.no_grad():
            action, _, latent = model(qpos, image, tactile, None, tactile_reference=reference)
        self.assertTrue(torch.isfinite(action).all())
        self.assertEqual(latent, [None, None])

    def test_dtm_threshold_equality_is_background(self):
        model = make_model()
        model.tactile_token_similarity_threshold = 0.0
        reference = torch.tensor([1., 0., 0., 0.]).view(1, 1, 4, 1, 1).expand(1, 2, 4, 1, 1).clone()
        current = torch.zeros_like(reference)
        current[0, 0, 1] = 1  # cosine = 0, exactly the threshold: suppress
        current[0, 1, 0] = -1  # cosine = -1: retain
        tokens, _ = model.encode_tactile(current, reference)
        torch.testing.assert_close(tokens[0, 0], torch.zeros(4))
        torch.testing.assert_close(tokens[0, 1], torch.tensor([-1., 0., 0., 0.]))

    def test_pretrained_encoder_activation_and_checkpoint_roundtrip(self):
        # The supplied pretraining implementation uses tanh, including saturation.
        ff = FeedForward(2, 2)
        with torch.no_grad():
            for layer in (ff.net[0], ff.net[2]):
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()
        x = torch.tensor([[-2., 3.]])
        torch.testing.assert_close(ff(x), torch.tanh(x))
        kwargs = dict(image_size=16, patch_size=4, dim=8, depth=1, heads=2,
                      mlp_dim=16, dim_head=4, token_pool_size=2)
        encoder = TactileEncoder(**kwargs)
        images = torch.randn(2, 3, 16, 16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tactile.pt'
            # Exercise the original pretrained checkpoint's model.encoder prefix.
            weights = {'model.' + k: v for k, v in encoder.state_dict().items()}
            torch.save({'state_dict': weights}, path)
            restored = TactileEncoder(path=path, **kwargs)
            torch.testing.assert_close(restored(images)[0], encoder(images)[0])
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))
            del weights[next(iter(weights))]
            torch.save({'state_dict': weights}, path)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                TactileEncoder(path=path, **kwargs)

    def test_multihead_readout_matches_independent_sdpa_reference(self):
        attention = CAATMultiheadAttention(8, 2).double()
        query = torch.randn(3, 2, 8, dtype=torch.float64)
        memory = torch.randn(9, 2, 8, dtype=torch.float64)
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, -1] = True
        attached = torch.tensor([0., 1.], dtype=torch.float64)
        actual, _, _ = attention(query, memory, memory, key_padding_mask=mask,
                                 len_image_tokens=4, len_tactile_tokens=3, attached=attached)
        # Independently use PyTorch SDPA for each modality and head.
        q = F.linear(query, attention.q_proj.weight, attention.q_proj.bias).permute(1, 0, 2).reshape(2, 3, 2, 4).transpose(1, 2)
        k = F.linear(memory, attention.k_proj.weight, attention.k_proj.bias).permute(1, 0, 2).reshape(2, 9, 2, 4).transpose(1, 2)
        v = F.linear(memory, attention.v_proj.weight, attention.v_proj.bias).permute(1, 0, 2).reshape(2, 9, 2, 4).transpose(1, 2)
        reads = []
        for lo, hi in ((0, 2), (2, 6), (6, 9)):
            reads.append(F.scaled_dot_product_attention(q, k[:, :, lo:hi], v[:, :, lo:hi],
                                                       attn_mask=(~mask[:, None, None, lo:hi])))
        visual = torch.tensor([.7, .3], dtype=torch.float64).view(2, 1, 1, 1)
        tactile = torch.tensor([.3, .7], dtype=torch.float64).view(2, 1, 1, 1)
        combined = reads[0] + visual * reads[1] + tactile * reads[2]
        combined = combined.transpose(1, 2).reshape(2, 3, 8).transpose(0, 1)
        expected = F.linear(combined, attention.out_proj.weight, attention.out_proj.bias)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_fixed_scaling_survives_checkpoint_loading(self):
        source = CAATMultiheadAttention(4, 1, image_contact_weight=.1, tactile_contact_weight=.9)
        restored = CAATMultiheadAttention(4, 1)
        restored.load_state_dict(source.state_dict())
        torch.testing.assert_close(restored.image_contact_weight, torch.tensor(.1))
        torch.testing.assert_close(restored.tactile_contact_weight, torch.tensor(.9))
        self.assertNotIn('image_contact_weight', dict(restored.named_parameters()))
        self.assertNotIn('tactile_contact_weight', dict(restored.named_parameters()))

    def test_rectangular_patch_pooling_preserves_spatial_positions(self):
        encoder = TactileEncoder(image_size=(8, 32), patch_size=4, dim=8, depth=1,
                                 heads=2, dim_head=4, mlp_dim=16, token_pool_size=2)
        tokens = torch.arange(16.).view(1, 16, 1)
        expected = torch.tensor([1.5, 5.5, 9.5, 13.5]).view(1, 4, 1)
        torch.testing.assert_close(encoder._pool_tokens(tokens), expected)

    def test_act_padding_is_ignored_and_final_decoder_layer_is_used(self):
        model = make_model().eval()
        qpos, image = torch.randn(2, 3), torch.randn(2, 1, 3, 2, 2)
        tactile = torch.randn(2, 2, 4, 1, 2)
        actions = torch.randn(2, 2, 3)
        padding = torch.tensor([[False, True], [False, True]])
        decoded = []
        handle = model.transformer.register_forward_hook(lambda module, inputs, output: decoded.append(output[0]))
        first, _, latent1 = model(qpos, image, tactile, None, actions=actions,
                                  is_pad=padding, tactile_reference=tactile)
        handle.remove()
        torch.testing.assert_close(first, model.action_head(decoded[-1][-1]))
        changed = actions.clone()
        changed[:, -1] = 1000
        _, _, latent2 = model(qpos, image, tactile, None, actions=changed,
                             is_pad=padding, tactile_reference=tactile)
        for a, b in zip(latent1, latent2):
            torch.testing.assert_close(a, b)
        with self.assertRaisesRegex(ValueError, 'image shape'):
            model(qpos, image.repeat(1, 2, 1, 1, 1), tactile, None, tactile_reference=tactile)
        with self.assertRaisesRegex(ValueError, 'is_pad'):
            model(qpos, image, tactile, None, actions=actions,
                  is_pad=padding.float(), tactile_reference=tactile)

    def test_invalid_transformer_shapes_fail_before_attention(self):
        model = CAATTransformer(d_model=4, nhead=1, num_encoder_layers=1,
                                num_decoder_layers=1, dim_feedforward=8)
        inputs = dict(src=torch.randn(2, 4, 2, 2), mask=None, query_embed=torch.randn(3, 4),
                      pos_embed=torch.zeros(1, 4, 2, 2), latent_input=torch.randn(2, 4),
                      tactile_input=torch.randn(2, 2, 4), proprio_input=torch.randn(2, 4),
                      attached=torch.ones(2))
        for key, value in [('tactile_input', torch.randn(1, 2, 4)),
                           ('pos_embed', torch.zeros(1, 4, 3, 3)),
                           ('mask', torch.ones(2, 8, dtype=torch.bool)),
                           ('proprio_input', torch.randn(1, 4))]:
            invalid = dict(inputs, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                model(**invalid)

    def test_transformer_both_norm_paths(self):
        for pre_norm in (False, True):
            model = CAATTransformer(d_model=4, nhead=1, num_encoder_layers=1,
                                    num_decoder_layers=1, dim_feedforward=8,
                                    dropout=0, normalize_before=pre_norm)
            output, _ = model(torch.randn(2, 4, 2, 2), None, torch.randn(3, 4),
                              torch.zeros(2, 4, 2, 2), latent_input=torch.randn(2, 4),
                              tactile_input=torch.randn(2, 2, 4),
                              proprio_input=torch.randn(2, 4), attached=torch.tensor([0., 1.]))
            self.assertEqual(output.shape, (1, 2, 3, 4))
            self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':
    unittest.main()
