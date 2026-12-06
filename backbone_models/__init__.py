"""CAAT action-chunk prediction template."""

def build_ACT_model(args):
    from .detr_vae import build
    return build(args)
