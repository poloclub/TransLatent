"""Choose each relation's template: recall of every CounterFact (relation, template) on 60 subjects, for one model.

Run on the two pilot models (paper/config/fact_fitted_rotation.yaml) before any swap. protocol.facts() then keeps, per
relation, the template with the best mean recall, and the 16 relations with the best such recall.
Writes pilot_MODEL.json in the results folder.

Usage: python -m paper.experiments.appendix.fact_fitted_rotation.pilot MODEL [--out-dir DIR]
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch

from paper.experiments.appendix.fact_fitted_rotation.protocol import CFG, MODELS, OUT, encode_key, first_token, load, pad, pad_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--out-dir", default=OUT)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    from datasets import load_dataset
    templates, answers = defaultdict(Counter), defaultdict(dict)
    for r in load_dataset(CFG["facts"]["dataset"], split="train"):
        rw = r["requested_rewrite"]
        templates[rw["relation_id"]][rw["prompt"]] += 1
        answers[rw["relation_id"]].setdefault(rw["subject"], rw["target_true"]["str"])
    tok, model, start = load(args.model)
    res = {}
    for relation in sorted(templates):
        random.seed(0)
        subjects = random.sample(sorted(answers[relation]), min(CFG["facts"]["pilot_subjects"], len(answers[relation])))
        truth = torch.tensor([first_token(tok, answers[relation][s]) for s in subjects])
        for template in templates[relation]:
            ids = [encode_key(tok, start, template, s)[0] for s in subjects]
            x, mask = pad(ids, pad_id(tok), "cuda")
            logits = model(input_ids=x, attention_mask=mask).logits
            last = torch.tensor([len(i) - 1 for i in ids], device="cuda")
            top = logits[torch.arange(len(ids), device="cuda"), last].argmax(-1).cpu()
            res[f"{relation}|||{template}"] = dict(recall=float((top == truth).float().mean()), n_subjects=len(answers[relation]),
                                                   n_answers=len(set(answers[relation].values())))
        best = max((k for k in res if k.startswith(relation + "|||")), key=lambda k: res[k]["recall"])
        print(f"{args.model} {relation}: best {res[best]['recall']:.2f} with {best.split('|||')[1]!r}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"pilot_{args.model}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
