"""The parts of a block's MLP needed to say what each neuron writes into the stream.

Architectures differ: Gemma 4 and OLMo 3 put a norm after the MLP, Granite scales each sublayer by a residual multiplier,
Gemma 4 multiplies the whole block output by a layer scalar, and Apertus has an MLP with no gate.
"""
import torch


def norm_before_mlp(block):
    """The norm the MLP reads the stream through, or None when it reads the raw stream (OLMo 3 normalizes only after
    each sublayer, and its post_attention_layernorm normalizes the attention output, not the MLP input)."""
    if hasattr(block, "post_feedforward_layernorm") and not hasattr(block, "pre_feedforward_layernorm"):
        return None
    for name in ("pre_feedforward_layernorm", "feedforward_layernorm", "post_attention_layernorm", "ln_2"):
        if hasattr(block, name):
            return getattr(block, name)
    raise ValueError("unknown block")


def mlp_input(block):
    """The module whose first input is the stream exactly as the MLP path receives it."""
    norm = norm_before_mlp(block)
    return norm if norm is not None else block.mlp


def norm_scale(module, width=None):
    """The per-coordinate multiplier of an RMS-style norm, whatever its parametrization: the norm applied to a constant
    vector of rms 1000 (normalized value 1). Ones when module is None."""
    if module is None:
        return torch.ones(width)
    p = next(module.parameters())
    x = torch.full((1, p.shape[0]), 1000.0, device=p.device, dtype=torch.float32)
    with torch.no_grad():
        return module(x).float()[0]


def block_scales(block):
    """(stream scale, MLP-output scale) of a block: out = stream_scale * h + mlp_scale * mlp_part."""
    s = getattr(block, "layer_scalar", None)
    if s is not None:
        s = float(s.float().reshape(-1)[0]) if hasattr(s, "float") else float(s)
        return s, s
    return 1.0, float(getattr(block, "residual_multiplier", 1.0))


def mlp_writes(block):
    """(neurons x width) write vectors of the block's MLP: the down projection's columns, times the post-MLP norm's weight
    and the block's output scale."""
    mlp = block.mlp
    if hasattr(mlp, "down_proj"):
        w = mlp.down_proj.weight.float()
        if hasattr(block, "post_feedforward_layernorm"):
            w = w * norm_scale(block.post_feedforward_layernorm).to(w.device)[:, None]
        return (w * block_scales(block)[1]).T
    if hasattr(mlp, "c_proj"):                      # GPT-2: Conv1D weights are (in, out)
        return mlp.c_proj.weight.float()
    if hasattr(mlp, "dense_4h_to_h"):               # GPT-NeoX
        return mlp.dense_4h_to_h.weight.float().T
    raise ValueError("unknown MLP")
