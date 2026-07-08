# transformer-from-scratch

Minimal encoder-decoder Transformer (Vaswani et al., 2017) implemented from scratch in PyTorch.

## Usage

```bash
pip install -r requirements.txt
python transformer.py
```

## Components

- `PositionalEncoding` — sinusoidal position embeddings
- `MultiHeadAttention` — scaled dot-product attention, multi-head
- `FeedForward` — position-wise FFN (Linear -> ReLU -> Linear)
- `TransformerEncoderLayer` / `TransformerDecoderLayer` — attention + FFN with residual + layer norm
- `TransformerEncoder` / `TransformerDecoder` — layer stacks with embedding + positional encoding
- `Transformer` — full encoder-decoder model
