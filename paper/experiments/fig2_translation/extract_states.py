"""Cache one model's token states at its frame block for the shared documents, and the normalization gain of the block
after it.

Even documents are for fitting, odd documents for scoring. States are kept in bfloat16 at every position.
Writes the states and gains files of paper/config/data.yaml (or the random-weight states with --random).

Usage: python -m paper.experiments.fig2_translation.extract_states MODEL [--random]
"""
import argparse

import torch

import translatent as tl
from paper.common import ALL_MODELS, Log, config, encode, load_docs, load_model, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(ALL_MODELS))
    parser.add_argument("--random", action="store_true", help="replace the weights by a fresh initialization (seed 0)")
    args = parser.parse_args()
    cfg = config("fig2_translation")["states"]
    log = Log()
    torch.set_grad_enabled(False)

    tok, model = load_model(args.model, random_weights=args.random)
    layer = ALL_MODELS[args.model]["block"]
    gain = tl.read_gain(model, layer)
    torch.save(dict(gain=gain), path("random_gains" if args.random else "gains", make=True, model=args.model))

    docs = load_docs("shared")
    out = {"layer": layer}
    with tl.capture(model, layer) as seen:
        for split, parity, n in (("fit", 0, cfg["fit_documents"]), ("ev", 1, cfg["eval_documents"])):
            rows = []
            for d, text in [(d, t) for d, t in enumerate(docs) if d % 2 == parity][:n]:
                ids, offsets = encode(tok, args.model, text, cfg["max_tokens"])
                model(torch.tensor([ids], device=model.device))
                rows.append(dict(d=d, ids=ids, offs=offsets, H=seen["states"][0].to(torch.bfloat16).cpu()))
            out[split] = rows
            log(f"{args.model} {split}: {len(rows)} documents, {sum(len(r['ids']) for r in rows)} positions")
    torch.save(out, path("random_states" if args.random else "states", make=True, model=args.model))


if __name__ == "__main__":
    main()
