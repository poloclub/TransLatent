"""Continuations for the tree panel: each model steered along the highlighted feature of one dictionary size.

The features are the highlighted path of the tree (results/main/fig3/tree_labels.json). The direction is the feature's
decoder row through the model's write map, times its 95th-percentile activation (over a quarter of the training
windows) and a strength, added at the frame's block at every position, as in generate.py. Every model continues the same
opener, 128 samples at a time, a few rounds. Complete short sentences that name the theme are kept as candidates.
Writes results/main/fig3/tree_samples.json.

Usage: python -m paper.experiments.fig3_steering.tree_samples [--out FILE]
"""
import argparse
import re

import torch

import translatent as tl
from paper.common import FIT_ORDER, MODELS, RESULTS, Log, config, load_model, path, result, save_json

THEME = re.compile(r"ghost|haunt|spirit|paranormal|apparition|spook|phantom|supernatural|s[eé]ance|legend|eerie", re.I)
AVOID = re.compile(r"murder|kill|tortur|blood|death|died|suicide|rape|corpse|hang", re.I)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=RESULTS / "main/fig3/tree_samples.json")
    args = parser.parse_args()
    cfg = config("fig3_steering")["tree_samples"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"
    frame = tl.Frame.load(path("frame_joint"))
    path_nodes = {size: f for size, f in result("main/fig3/tree_labels.json")["highlighted_path"]}
    windows = torch.load(path("windows_joint"), weights_only=False, mmap=True)
    rows = windows["tr"].bool().nonzero().flatten()[::4]
    directions = {}
    for size, f in path_nodes.items():
        d = tl.Dictionary.load(path("dictionary", frame="joint", size=size)).to(dev)
        mean_act = sum(d.encode(windows["Z"][m][rows].to(dev))[:, f] for m in FIT_ORDER) / len(FIT_ORDER)
        directions[size] = (d.Wd[f].cpu(), float(torch.quantile(mean_act[mean_act > 0], 0.95)))
        log(f"{size}: feature {f} fires on {float((mean_act > 0).float().mean()):.4f} of windows")
    del windows

    out = {}
    for m, size in cfg["steered"].items():
        tok, model = load_model(m)
        bos = tl.start_token(tok, MODELS[m]["bos"])
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        row, a95 = directions[size]
        vector = (row.to(dev) @ frame.write_maps[m].to(dev).float()) * a95 * cfg["strength"]
        ids = ([bos] if bos is not None else []) + tok(cfg["opener"], add_special_tokens=False)["input_ids"]
        texts = []
        with tl.steering(model, MODELS[m]["block"], vector):
            for seed in range(cfg["seeds"]):
                torch.manual_seed(seed)
                o = model.generate(torch.tensor([ids] * 128, device=dev), max_new_tokens=cfg["new_tokens"], do_sample=True,
                                   temperature=0.8, top_p=0.9, pad_token_id=pad)
                texts += [" ".join(tok.decode(r[len(ids):], skip_special_tokens=True).split()) for r in o]
        candidates = {}
        for t in texts:
            first = re.match(r"^(.*?[.!?])(\s|$)", t)         # the first complete sentence
            if first and 3 <= len(first.group(1).split()) <= 7 and THEME.search(first.group(1)) and not AVOID.search(first.group(1)):
                candidates[first.group(1)] = candidates.get(first.group(1), 0) + 1
        out[m] = dict(size=size, n=len(texts), with_key=sum(bool(THEME.search(t)) for t in texts),
                      candidates=sorted(candidates.items(), key=lambda kv: (len(kv[0]), -kv[1])), all=texts)
        log(f"{m} ({size}): {out[m]['with_key']} of {len(texts)} samples name the theme")
        del model
        torch.cuda.empty_cache()
    save_json(dict(opener=cfg["opener"], strength=cfg["strength"], out=out), args.out)


if __name__ == "__main__":
    main()
