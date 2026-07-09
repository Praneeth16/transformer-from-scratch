# transformer-from-scratch

Minimal encoder-decoder Transformer (Vaswani et al., 2017) implemented from scratch in PyTorch.

## Interactive Visualization

Open `index.html` in a browser to explore an interactive SVG walkthrough of the full
encoder-decoder architecture, including positional encodings, multi-head attention,
residual connections, layer norms, feed-forward networks, and output logits.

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
