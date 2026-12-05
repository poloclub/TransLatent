"""TransLatent with no paired text: each model reads only its own documents.

  extract MODEL   token states of one model on its own documents, with the input token at each position
                  (writes own_states in paper/config/data.yaml)
  fit             one frame per seed (frame_unpaired) and the held-out transport cost of each
                  (writes results/main/fig2/unpaired_fit.json). The seed to report is the one with the lowest cost,
                  the only signal available without pairs.
Score the chosen frame with:
  python -m paper.experiments.fig2_translation.stitch RECEIVER --frame <frame_unpaired of the pick> --name unp
      --out results/main/fig2/stitch_unpaired/RECEIVER.json

Usage: python -m paper.experiments.fig2_translation.unpaired extract MODEL
       python -m paper.experiments.fig2_translation.unpaired fit [SEED ...] [--out FILE]
"""
import argparse

import torch

import translatent as tl
from paper.common import FIT_ORDER, Log, MODELS, RESULTS, config, load_docs, load_model, path, save_json


def extract(cfg, m, log):
    torch.set_grad_enabled(False)
    tok, model = load_model(m)
    bos = tl.start_token(tok, MODELS[m]["bos"])
    split, first, stop = cfg["documents"][m]
    dtype = getattr(torch, cfg["dtype"].get(m, "float16"))
    states, ids_all = [], []
    with tl.capture(model, MODELS[m]["block"]) as seen:
        for text in load_docs(split)[first:stop]:
            ids = list(tok(text, add_special_tokens=False, truncation=True, max_length=cfg["max_tokens"])["input_ids"])
            if bos is not None:
                ids = [bos] + ids
            if len(ids) < 3:
                continue
            model(torch.tensor([ids], device=model.device))
            # position 0 is left out, as everywhere
            states.append(seen["states"][0, 1:].float().to(dtype).cpu())
            ids_all.append(torch.tensor(ids[1:]))
    x, ids = torch.cat(states), torch.cat(ids_all)
    torch.save(dict(x=x, ids=ids, documents=[split, first, stop]), path("own_states", make=True, model=m))
    log(f"{m}: {tuple(x.shape)}")


def token_strings(tok, ids):
    """The decoded string of each token, or '' for whitespace and tokens that do not decode on their own."""
    strings = {}
    for i in ids.unique().tolist():
        s = tok.decode([i])
        strings[i] = s if s.strip() and "�" not in s else ""
    return [strings[i] for i in ids.tolist()]


def fit(cfg, seeds, out, log):
    from transformers import AutoTokenizer
    order = FIT_ORDER
    states, strings, gains = {}, {}, {}
    for m in order:
        s = torch.load(path("own_states", model=m), weights_only=False)
        states[m] = s["x"]
        tok = AutoTokenizer.from_pretrained(MODELS[m]["hf"], revision=MODELS[m].get("revision"))
        strings[m] = token_strings(tok, s["ids"])
        gains[m] = torch.load(path("gains", model=m))["gain"]
        log(f"{m}: {len(states[m])} positions of its own documents")
    summary = dict(n_anchor=cfg["anchors"], units="gsqrt", iters=cfg["iters"], seeds={})
    for seed in seeds:
        frame, cost = tl.fit_unpaired(states, strings, gains=gains, seed=seed, anchors=cfg["anchors"], iters=cfg["iters"],
                                      batch=cfg["batch"], n_fit=cfg["fit_states"], n_heldout=cfg["heldout_states"])
        frame.layers = {m: MODELS[m]["block"] for m in order}
        frame.save(path("frame_unpaired", make=True, seed=seed))
        summary["seeds"][str(seed)] = dict(ot_cost_heldout=cost)
        summary["blind_pick"] = min(summary["seeds"], key=lambda k: summary["seeds"][k]["ot_cost_heldout"])
        save_json(summary, out)
        log(f"seed {seed}: held-out transport cost {cost:.4f}; pick so far: seed {summary['blind_pick']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["extract", "fit"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--out", default=RESULTS / "main/fig2/unpaired_fit.json", help="summary file for fit")
    a = parser.parse_args()
    cfg = config("fig2_translation")["unpaired"]
    log = Log()
    if a.stage == "extract":
        extract(cfg, a.args[0], log)
    else:
        fit(cfg, [int(s) for s in a.args] or cfg["seeds"], a.out, log)


if __name__ == "__main__":
    main()
