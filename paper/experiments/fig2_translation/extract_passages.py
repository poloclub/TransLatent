"""Mean state of each 200-character window of the dictionary documents, at one model's frame block.

A token belongs to every window that contains its first character. The start token is left out.
Writes passages (paper/config/data.yaml): means (documents x windows x width, float16) and token counts.

Usage: python -m paper.experiments.fig2_translation.extract_passages MODEL
"""
import argparse
import json

import torch

import translatent as tl
from paper.common import DATA, MODELS, Log, config, data, load_model, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    args = parser.parse_args()
    cfg = config("fig2_translation")["passages"]
    log = Log()
    torch.set_grad_enabled(False)

    with open(data("corpus", DATA["corpus"]["passages"])) as f:
        docs = json.load(f)["docs"]
    tok, model = load_model(args.model)
    layer = MODELS[args.model]["block"]
    bos = tl.start_token(tok, MODELS[args.model]["bos"])
    means = torch.zeros(len(docs), cfg["count"], tl.models.hidden_size(model), dtype=torch.float16)
    count = torch.zeros(len(docs), cfg["count"])
    with tl.capture(model, layer) as seen:
        for i, text in enumerate(docs):
            enc = tok(text, add_special_tokens=False, truncation=True, max_length=cfg["max_tokens"], return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            if len(ids) < 3:
                continue
            model(torch.tensor([([bos] if bos is not None else []) + ids], device=model.device))
            h = seen["states"][0, 1 if bos is not None else 0:].float()
            starts = [o[0] for o in enc["offset_mapping"]]
            m, n = tl.window_means(h, starts, cfg["size"], cfg["stride"], cfg["count"])
            means[i], count[i] = m.half().cpu(), n.cpu()
            if i % 2000 == 0:
                log(f"{args.model}: document {i} of {len(docs)}")
    torch.save(dict(means=means, count=count, layer=layer), path("passages", make=True, model=args.model))
    log(f"done: windows with at least {cfg['min_tokens']} tokens {int((count >= cfg['min_tokens']).sum())}")


if __name__ == "__main__":
    main()
