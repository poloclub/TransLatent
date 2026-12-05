"""States of one model for the comparison: the key of every fact after every block, and the shared documents.

keys       for every fact of protocol.facts(): whether the model knows it, its top next token, and the key (the state at
           the last subject token) after every block, in bfloat16
documents  with --documents: token states of the 125 fitting and 125 held-out documents of the shared split, after the
           blocks at every depth searched and at half depth, with the next block's normalization gain at each
The keys go to the fact_keys path and the documents to the fact_documents path (paper/config/data.yaml).

Usage: python -m paper.experiments.appendix.fact_fitted_rotation.extract MODEL [--documents | --documents-only] [--limit N]
"""
import argparse

import numpy as np
import torch

import translatent as tl
from paper.common import Log, load_docs, path
from paper.experiments.appendix.fact_fitted_rotation.protocol import (CFG, MODELS, depth_layers, encode_key, facts, first_token,
                                                                      load, pad, pad_id)


def keys(tok, model, start, log, limit=None, batch=128):
    fs = facts()
    fs = fs[:limit] if limit else fs
    enc = [encode_key(tok, start, f["template"], f["subject"]) for f in fs]
    truth = torch.tensor([first_token(tok, f["answer"]) for f in fs])
    blocks = tl.blocks(model)
    seen = {}

    def hook(layer):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            seen[layer] = h[torch.arange(len(seen["pos"]), device=h.device), seen["pos"]].to(torch.bfloat16).cpu()
        return fn

    handles = [b.register_forward_hook(hook(l)) for l, b in enumerate(blocks)]
    out, top1 = [], []
    for i in range(0, len(fs), batch):
        ids = [e[0] for e in enc[i:i + batch]]
        seen["pos"] = torch.tensor([e[1] for e in enc[i:i + batch]], device="cuda")
        x, mask = pad(ids, pad_id(tok), "cuda")
        logits = model(input_ids=x, attention_mask=mask).logits
        last = torch.tensor([len(t) - 1 for t in ids], device="cuda")
        top1.append(logits[torch.arange(len(ids), device="cuda"), last].argmax(-1).cpu())
        out.append(torch.stack([seen[l] for l in range(len(blocks))], 1))
        if i % (batch * 20) == 0:
            log(f"keys {i}/{len(fs)}")
    for h in handles:
        h.remove()
    top1 = torch.cat(top1)
    known = top1 == truth
    log(f"{len(fs)} facts, known {float(known.float().mean()):.3f}, {len(blocks)} blocks")
    return dict(n_layers=len(blocks), fids=[f["fid"] for f in fs], recall=known, top1=top1, ans_tok=truth,
                subj_pos=[e[1] for e in enc], keys=torch.cat(out))


def documents(name, tok, model, log):
    n = len(tl.blocks(model))
    layers = sorted(set(depth_layers(n, CFG["depths"]) + [n // 2]))
    seen = {}
    handles = [tl.blocks(model)[l].register_forward_hook(
        lambda mod, inp, out, l=l: seen.__setitem__(l, (out[0] if isinstance(out, tuple) else out)[0].to(torch.bfloat16).cpu()))
        for l in layers]
    texts = load_docs("shared")
    out = dict(layers=layers, n_layers=n, gains={l: tl.read_gain(model, l).float().cpu() for l in layers})
    for split, parity in (("fit", 0), ("ev", 1)):
        rows = []
        for d, text in [(d, t) for d, t in enumerate(texts) if d % 2 == parity][:CFG["documents"]]:
            ids, offsets = tl.encode(tok, text, use_start=MODELS[name]["bos"], max_length=1023)
            model(torch.tensor([ids], device="cuda"))
            rows.append(dict(d=d, ids=ids, offs=np.array(offsets), H={l: seen[l] for l in layers}))
        out[split] = rows
        log(f"documents {split}: {len(rows)}, {sum(len(r['ids']) for r in rows)} positions, blocks {layers}")
    for h in handles:
        h.remove()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--documents", action="store_true", help="also the document states")
    parser.add_argument("--documents-only", action="store_true", help="only the document states")
    parser.add_argument("--limit", type=int, help="only the first N facts (a quick check)")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    log = Log()
    tok, model, start = load(args.model)
    if not args.documents_only:
        torch.save(dict(model=args.model, **keys(tok, model, start, log, args.limit)), path("fact_keys", make=True, model=args.model))
        log("keys saved")
    if args.documents or args.documents_only:
        torch.save(documents(args.model, tok, model, log), path("fact_documents", make=True, model=args.model))
        log("documents saved")


if __name__ == "__main__":
    main()
