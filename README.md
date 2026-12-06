# CAAT: Contact-Aware Attention

Implementation template for CAAT, including Dynamic Tactile Masking and
Contact-Aware Attention Scaling, with an ACT integration example.
See the camera-ready paper for method details.

## Code Structure

```text
backbone_models/
  caat_transformer.py    # CAAT attention and Transformer
  detr_vae.py            # ACT integration and tactile masking
  tactile_encoder.py    # Tactile ViT encoder
  contact_classifier.py # Contact detector
  backbone.py           # Visual backbone
  position_encoding.py  # Position encoding
  transformer.py        # Shared Transformer encoder
example_caat.py          # Minimal usage example
requirements.txt        # Dependencies
tests/                  # Implementation checks
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the example from this directory:

```bash
python example_caat.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```
