"""Facts the source knows and the receiver does not, carried over in the source's states.

CounterFact true facts: the prompt with the subject filled in, and the true attribute. A model knows a fact when the first
token of " {attribute}" is its top prediction after the prompt, and does not know it when that token is outside its top 10.
The receiver reads the prompt after "Text: " (the same prefix it is later scored with).
For each fact, the source reads the prompt after the same prefix. Its states for the prompt's tokens are translated into
the receiver and placed at a run of placeholder tokens after the receiver's prefix. Then the receiver's next-token
prediction is read. Conditions ({key}: what fills the placeholders):
  B_text         the receiver reads the prompt itself (no placeholders): its own wrong answer, by selection
  own            the receiver's own states for the prompt: the placeholder harness reproducing the receiver
  A_hub          TransLatent: the source's states through the joint frame
  A_ridge        the fitted linear map, on the source's states read without the prefix; A_ridge_p with it
  A_trained      the map trained on the receiver's loss (Fig. 2)
  unrelated_hub  the previous fact's source states through the frame
Each case keeps, per condition, the rank and log-probability of the true token and the top 5 predictions.
Writes results/main/table1/facts/{A}__{B}.json.

Usage: python -m paper.experiments.table1_meaning.facts SOURCE TARGET [--out FILE]
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

import translatent as tl
from paper.baselines import TokenRidge
from paper.common import MODELS, RESULTS, Log, config, load_model, path, save_json


def fit_ridge(a, b, cfg):
    """The fitted linear map from the cached states of the fit documents, as fig2_translation/fit_linear_maps.py."""
    sa = torch.load(path("states", model=a), weights_only=False)["fit"]
    sb = torch.load(path("states", model=b), weights_only=False)["fit"]
    ridge = TokenRidge(sa[0]["H"].shape[1], sb[0]["H"].shape[1], penalties=cfg["penalties"])
    for ra, rb in zip(sa, sb):
        ia, ib = tl.pair_positions(ra["offs"], rb["offs"])
        if len(ia) >= cfg["min_paired"]:
            ridge.add(ra["H"][ia].cuda().float(), rb["H"][ib].cuda().float(), val=ra["d"] % 4 == 2)
    return ridge.solve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=list(MODELS))
    parser.add_argument("target", choices=list(MODELS))
    parser.add_argument("--out")
    args = parser.parse_args()
    a, b = args.source, args.target
    cfg = config("table1_meaning")["facts"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"

    tok_a, model_a = load_model(a)
    tok_b, model_b = load_model(b)
    layer_a, layer_b = MODELS[a]["block"], MODELS[b]["block"]
    bos_a, bos_b = tl.start_token(tok_a, MODELS[a]["bos"]), tl.start_token(tok_b, MODELS[b]["bos"])
    start = lambda bos: [bos] if bos is not None else []
    frame = tl.Frame.load(path("frame_joint")).to(dev)
    ridge = fit_ridge(a, b, config("fig2_translation")["ridge"])
    log(f"fitted linear map: penalty {ridge.lam}, validation R2 {ridge.val_r2:.3f}")
    trained = {k: v.to(dev).float() for k, v in torch.load(path("trained", source=a, target=b)).items() if torch.is_tensor(v)}
    to_b = frame.read_maps[a] @ frame.write_maps[b]
    maps = {
        "hub": lambda x: frame.mean[b] + (x - frame.mean[a]) @ to_b,
        "trained": lambda x: ((x - trained["mA"]) / trained["sdA"] @ trained["W"] + trained["c"]) * trained["sdB"] + trained["mB"],
    }

    prefix = cfg["prefix"]
    prefix_a = start(bos_a) + tok_a(prefix, add_special_tokens=False)["input_ids"]
    prefix_b = start(bos_b) + tok_b(prefix, add_special_tokens=False)["input_ids"]
    placeholder = tok_b(cfg["placeholder"], add_special_tokens=False)["input_ids"][-1]

    def log_probs(model, ids):
        return F.log_softmax(model(torch.tensor([ids], device=dev)).logits[0, -1].float(), -1)

    def read_b(fill):
        """The receiver's next-token log-probabilities with fill placed after its prefix."""
        ids = prefix_b + [placeholder] * len(fill)
        with tl.stitch(model_b, layer_b, fill, positions=list(range(len(prefix_b), len(ids)))):
            return log_probs(model_b, ids)

    # screen the facts: who knows what
    ds = load_dataset(cfg["dataset"], split="train")
    cases = []
    for row in ds.select(range(min(cfg["n_cases"], len(ds)))):
        rw = row["requested_rewrite"]
        cases.append(dict(prompt=rw["prompt"].format(rw["subject"]), target=rw["target_true"]["str"], relation=rw["relation_id"]))
    for c in cases:
        lp_a = log_probs(model_a, start(bos_a) + tok_a(c["prompt"], add_special_tokens=False)["input_ids"])
        lp_b = log_probs(model_b, start(bos_b) + tok_b(prefix + " " + c["prompt"], add_special_tokens=False)["input_ids"])
        t_a = tok_a(" " + c["target"], add_special_tokens=False)["input_ids"][0]
        t_b = tok_b(" " + c["target"], add_special_tokens=False)["input_ids"][0]
        c["rank_A"], c["rank_B"], c["tok_B"] = int((lp_a > lp_a[t_a]).sum()) + 1, int((lp_b > lp_b[t_b]).sum()) + 1, t_b
    groups = {"A_knows_B_not": [c for c in cases if c["rank_A"] == 1 and c["rank_B"] > 10],
              "both_know": [c for c in cases if c["rank_A"] == 1 and c["rank_B"] == 1],
              "neither": [c for c in cases if c["rank_A"] > 10 and c["rank_B"] > 10]}
    log("groups: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))

    res = dict(A=a, B=b, layers=[layer_a, layer_b], n_cases_screened=len(cases), group_sizes={k: len(v) for k, v in groups.items()},
               groups={}, cases={})
    for name, group in groups.items():
        stats = {}
        prev = None
        for c in group[: cfg["max_per_group"]]:
            text = tok_a(" " + c["prompt"], add_special_tokens=False)["input_ids"]
            with tl.capture(model_a, layer_a) as seen:
                model_a(torch.tensor([start(bos_a) + text], device=dev))
                h_a = seen["states"][0, len(start(bos_a)):].float()
                model_a(torch.tensor([prefix_a + text], device=dev))
                h_ap = seen["states"][0, len(prefix_a):].float()        # the prompt's tokens, read after the prefix
            ids_b = prefix_b + tok_b(" " + c["prompt"], add_special_tokens=False)["input_ids"]
            with tl.capture(model_b, layer_b) as seen:
                lp_text = log_probs(model_b, ids_b)
                h_b = seen["states"][0, len(prefix_b):].float()
            dists = {"B_text": lp_text, "own": read_b(h_b), "A_ridge": read_b(ridge(h_a)), "A_ridge_p": read_b(ridge(h_ap))}
            for k, f in maps.items():
                dists[f"A_{k}"] = read_b(f(h_ap))
                if prev is not None:
                    dists[f"unrelated_{k}"] = read_b(f(prev[torch.arange(len(h_ap), device=dev) % len(prev)]))
            prev = h_ap
            rec = dict(prompt=c["prompt"], target=c["target"], relation=c["relation"], rank_A=c["rank_A"], rank_B=c["rank_B"],
                       target_tok_B=tok_b.decode([c["tok_B"]]), n_tok_A=len(h_a), conds={})
            for k, lp in dists.items():
                t = c["tok_B"]
                top = lp.topk(5)
                rec["conds"][k] = dict(rank=int((lp > lp[t]).sum()) + 1, logp=float(lp[t]), top5=[tok_b.decode([int(i)]) for i in top.indices],
                                       top5_p=[float(x) for x in top.values.exp()])
                stats.setdefault(k, []).append(rec["conds"][k])
            res["cases"].setdefault(name, []).append(rec)
        res["groups"][name] = {k: dict(top1=float(np.mean([s["rank"] == 1 for s in v])), median_rank=float(np.median([s["rank"] for s in v])),
                                       rank_le_5=float(np.mean([s["rank"] <= 5 for s in v])), mean_logp=float(np.mean([s["logp"] for s in v])),
                                       n=len(v)) for k, v in stats.items()}
        log(f"{name}: " + " | ".join(f"{k} top-1 {s['top1']:.2f}" for k, s in res["groups"][name].items()))
    out = args.out or RESULTS / "main/table1/facts" / f"{a}__{b}.json"
    save_json(res, out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
