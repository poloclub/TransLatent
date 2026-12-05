"""Generate steered continuations for one model.

While the model continues each of the 20 openers, strength x direction is added to its state at the frame's block, at
every position. Every direction of prepare.py is run at every strength. Two more conditions: none (no steering) and
prompt ("This text is about {label}. " before the opener, no steering: the ceiling). Sampling at temperature 0.8 and
top-p 0.9, with one seed per batch of conditions, so a rerun in the same order gives the same samples. A partial run
is resumed from where it stopped.
Writes gen_{model}.json in the steering run folder (paper/config/data.yaml).

Usage: python -m paper.experiments.fig3_steering.generate MODEL
"""
import argparse
import json

import torch

import translatent as tl
from paper.common import MODELS, Log, config, load_model, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    args = parser.parse_args()
    cfg = config("fig3_steering")["steering"]
    log = Log()
    torch.set_grad_enabled(False)
    m = args.model
    run = path("steering_run")
    prep = json.load(open(run / "prep.json"))
    dirs = torch.load(run / f"dirs_{m}.pt")
    tok, model = load_model(m)
    bos = tl.start_token(tok, MODELS[m]["bos"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    encode = lambda s: ([bos] if bos is not None else []) + tok(s, add_special_tokens=False)["input_ids"]
    openers = [encode(o) for o in prep["openers"]]
    n_open, n_feat = len(openers), len(prep["features"])
    width = next(iter(dirs.values())).shape[1]

    units = [("none", -1, 0)] + [("prompt", f, 0) for f in range(n_feat)]
    units += [(c, f, s) for c in dirs for f in range(n_feat) for s in prep["strengths"]]
    out_file = run / f"gen_{m}.json"
    part = run / f"gen_{m}.json.part"
    gens = json.load(open(part))["gens"] if part.exists() else []
    per_batch = cfg["conditions_per_batch"]
    done = len(gens) // n_open
    start = done - done % per_batch
    gens = gens[: start * n_open]

    for b0 in range(start, len(units), per_batch):
        batch = units[b0:b0 + per_batch]
        rows, add = [], []
        for c, f, s in batch:
            if c == "prompt":
                rows += [encode(f"This text is about {prep['labels'][f].rstrip('.')}. " + o) for o in prep["openers"]]
            else:
                rows += openers
            add += [dirs[c][f] * s if c in dirs else torch.zeros(width)] * n_open
        longest = max(len(r) for r in rows)
        x = torch.tensor([[pad] * (longest - len(r)) + r for r in rows], device=model.device)          # left padding
        mask = torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows], device=model.device)
        torch.manual_seed(1000 + b0)
        # one steering vector per row, added at every position
        with tl.steering(model, MODELS[m]["block"], torch.stack(add).to(model.device)[:, None, :]):
            out = model.generate(x, attention_mask=mask, max_new_tokens=cfg["new_tokens"], do_sample=True,
                                 temperature=cfg["temperature"], top_p=cfg["top_p"], pad_token_id=pad)
        texts = tok.batch_decode(out[:, longest:], skip_special_tokens=True)
        for u, (c, f, s) in enumerate(batch):
            for o in range(n_open):
                gens.append(dict(cond=c, f=f, s=s, o=o, text=texts[u * n_open + o]))
        if (b0 // per_batch) % 20 == 0:
            log(f"{m}: condition {b0} of {len(units)}")
            with open(part, "w") as fh:
                json.dump(dict(model=m, gens=gens), fh)
    with open(out_file, "w") as fh:
        json.dump(dict(model=m, strengths=prep["strengths"], n_new=cfg["new_tokens"], gens=gens), fh)
    part.unlink(missing_ok=True)
    log("done")


if __name__ == "__main__":
    main()
