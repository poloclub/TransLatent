"""Agreement by band between a model and its fine-tune, with no map between them.

Both models read the same token ids (the base model's tokenizer) of the shared documents and are read after the block at
half their depth. Nothing is fitted: the fine-tune's state is used in the base model's coordinates after removing the
difference of the two mean states (first 20 held-out documents). The context part is the state minus the base model's
token table (fit documents) for both. Per band: cosine between the fine-tune's band and the base model's at every
position, and the base model's loss with its token table plus that band of the fine-tune.
Writes results/main/fig4/bands_finetunes/TAG.json.

Usage: python -m paper.experiments.fig4_shared_private.finetune_bands TAG [--out FILE]
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import translatent as tl
from paper.common import RESULTS, Log, config, load_docs, save_json
from paper.timescale import BANDS, bands_of, token_table


def main():
    cfg = config("fig4_shared_private")["finetunes"]
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=list(cfg["pairs"]))
    parser.add_argument("--out")
    args = parser.parse_args()
    base, finetune = cfg["pairs"][args.tag]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(base)
    bos = None if base in cfg["no_start_token"] else tok.bos_token_id
    docs = load_docs("shared")
    encode = lambda text: ([bos] if bos is not None else []) + list(tok(text, add_special_tokens=False, truncation=True,
                                                                         max_length=cfg["max_tokens"])["input_ids"])
    fit_ids = [encode(t) for d, t in enumerate(docs) if d % 2 == 0][:200]
    eval_ids = [i for i in (encode(t) for d, t in enumerate(docs) if d % 2 == 1) if len(i) >= 100][: cfg["eval_documents"]]
    try:
        tf = AutoTokenizer.from_pretrained(finetune)
        probe = tok.decode(eval_ids[0][1:200])
        same_tok = tok(probe, add_special_tokens=False)["input_ids"] == tf(probe, add_special_tokens=False)["input_ids"]
    except Exception as e:
        same_tok = f"tokenizer of the fine-tune not loaded ({type(e).__name__})"

    model = tl.load_lm(base, dtype=torch.bfloat16, device_map=dev).eval()
    ft = tl.load_lm(finetune, dtype=torch.bfloat16, device_map=dev).eval()
    layer = len(tl.blocks(model)) // 2
    assert len(tl.blocks(ft)) // 2 == layer
    log(f"{base} against {finetune}: block {layer} of {len(tl.blocks(model))}")

    def states(m, ids):
        with tl.capture(m, layer) as seen:
            out = m(torch.tensor([ids], device=dev))
        return out, seen["states"][0].float()

    fit_tokens, fit_states = [], []
    for ids in fit_ids:
        fit_tokens.append(torch.tensor(ids[1:]))
        fit_states.append(states(model, ids)[1][1:].cpu())
    table = token_table(torch.cat(fit_tokens), torch.cat(fit_states))
    mean = torch.cat(fit_states).mean(0).to(dev)
    del fit_states

    shift, n = 0, 0
    for ids in eval_ids[:20]:
        shift = shift + (states(ft, ids)[1][1:] - states(model, ids)[1][1:]).sum(0)
        n += len(ids) - 1
    shift = shift / n
    log(f"mean shift norm {float(shift.norm()):.2f} against mean state norm {float(mean.norm()):.2f}")

    loss, extra = {}, {}
    for d, ids in enumerate(eval_ids):
        x = torch.tensor([ids], device=dev)
        out, hb = states(model, ids)
        logits = out.logits[0]
        ha = states(ft, ids)[1]
        target = x[0, 1:]
        score = lambda lg: float(F.cross_entropy(lg[1:-1].float(), target[1:]))     # positions 1 to T-2 predict the next token
        tb = table(ids[1:], dev)
        cb, ca = hb[1:] - tb, ha[1:] - shift - tb
        own_bands, their_bands = bands_of(cb), bands_of(ca)
        conds = {"tokonly": tb, "full": tb + ca}
        stats = {"cos:full": float(F.cosine_similarity(ca, cb, dim=1).mean()),
                 "cos:state": float(F.cosine_similarity(ha[1:] - shift - mean, hb[1:] - mean, dim=1).mean())}
        for band in BANDS:
            conds[f"only:{band}"], conds[f"own_only:{band}"] = tb + their_bands[band], tb + own_bands[band]
            stats[f"cos:{band}"] = float(F.cosine_similarity(their_bands[band], own_bands[band], dim=1).mean())
            stats[f"var:{band}"] = float((own_bands[band] ** 2).sum() / (cb ** 2).sum())
        mean_states = mean.expand(len(hb), -1).clone()
        mean_states[0] = hb[0]
        with tl.stitch(model, layer, mean_states):
            result = {"native": score(logits), "mean": score(model(x).logits[0])}
        names = list(conds)
        for s in range(0, len(names), 12):
            chunk = names[s:s + 12]
            batch = hb[None].repeat(len(chunk), 1, 1)
            for k, name in enumerate(chunk):
                batch[k, 1:] = conds[name]
            with tl.stitch(model, layer, batch):
                lg = model(x.expand(len(chunk), -1)).logits
            for k, name in enumerate(chunk):
                result[name] = score(lg[k])
        for k, v in result.items():
            loss.setdefault(k, []).append(v)
        for k, v in stats.items():
            extra.setdefault(k, []).append(v)
    out = args.out or RESULTS / "main/fig4/bands_finetunes" / f"{args.tag}.json"
    save_json(dict(base=base, ft=finetune, tag=args.tag, block=layer, n_blocks=len(tl.blocks(model)),
                   same_tokenizer=same_tok if isinstance(same_tok, str) else bool(same_tok), n_docs=len(eval_ids), per_doc_loss=loss,
                   per_doc=extra, extra={k: float(np.mean(v)) for k, v in extra.items()}), out)
    log("bands " + " ".join(f"{band} {np.mean(extra[f'cos:{band}']):.3f}" for band in BANDS))


if __name__ == "__main__":
    main()
