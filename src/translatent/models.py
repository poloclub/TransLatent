"""Finding a model's decoder blocks, reading their states and the normalization gains the frame's units use."""
from contextlib import contextmanager

import torch

BLOCK_PATHS = ("model.layers", "model.language_model.layers", "transformer.h", "gpt_neox.layers")
NORM_NAMES = ("input_layernorm", "attention_layernorm", "pre_attention_layernorm", "ln_1", "norm1")


def blocks(model):
    """The list of decoder blocks of a Hugging Face causal language model."""
    for path in BLOCK_PATHS:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise ValueError(f"cannot find the decoder blocks of {type(model).__name__}")


def load_lm(name, **kwargs):
    """Load a causal language model, including ones shipped inside a vision-language wrapper."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    try:
        return AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise
        return AutoModelForImageTextToText.from_pretrained(name, **kwargs)


def hidden_size(model):
    config = model.config
    return config.hidden_size if hasattr(config, "hidden_size") else config.text_config.hidden_size


def read_gain(model, layer):
    """Per-coordinate gain of the normalization through which the block after `layer` reads the stream.

    Measured by passing random vectors through that normalization, so any parametrization of its weights is covered.
    Ones when the next block reads the raw stream.
    """
    bl = blocks(model)
    block = bl[min(layer + 1, len(bl) - 1)]
    for name in NORM_NAMES:
        if hasattr(block, name):
            norm = getattr(block, name)
            p = next(norm.parameters())
            gen = torch.Generator(device=p.device).manual_seed(0)
            x = torch.randn(256, p.shape[-1], device=p.device, dtype=torch.float32, generator=gen)
            with torch.no_grad():
                y = norm(x.to(p.dtype)).float()
            unit = x / x.pow(2).mean(1, keepdim=True).sqrt()
            return (y / unit).median(0).values.cpu()
    return torch.ones(hidden_size(model))


def start_token(tokenizer, use=True):
    """The id to put before a document: the tokenizer's start token, or None if it has none or use is False."""
    return tokenizer.bos_token_id if use else None


def encode(tokenizer, text, use_start=True, max_length=1023):
    """Token ids and character offsets of a document, with the start token (offsets (0, 0)) when there is one."""
    enc = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    bos = start_token(tokenizer, use_start)
    if bos is not None:
        ids, offsets = [bos] + ids, [(0, 0)] + offsets
    return ids, offsets


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, new):
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


@contextmanager
def capture(model, layer):
    """Record the output of one block. Yields a dict whose "states" entry holds the last output (batch, seq, d)."""
    store = {}
    handle = blocks(model)[layer].register_forward_hook(lambda mod, inp, out: store.__setitem__("states", _hidden(out)))
    try:
        yield store
    finally:
        handle.remove()


@contextmanager
def edit_block(model, layer, fn):
    """Replace the output h of one block with fn(h) while the context is open."""
    handle = blocks(model)[layer].register_forward_hook(lambda mod, inp, out: _replace(out, fn(_hidden(out))))
    try:
        yield
    finally:
        handle.remove()
