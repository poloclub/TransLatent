"""Shared pieces of the comparison with a rotation fitted to facts, after the Plato's Key report (Hazy Research, 2026).

The report's protocol, as far as it states it: a fact's key is a model's state at the last token of the subject. A map
fitted on the keys of facts both models know carries model A's key for subject s1 into model B's run on another subject
s2 of the same relation ("France" into "The capital of Germany is"). The swap succeeds when B then answers for s1.

The report leaves some methodological details unstated, and they are fixed here. Facts are CounterFact's true facts, the
16 relations chosen by pilot.py, with one template per relation so that two prompts of a relation differ only in the
subject. A model knows a fact when its top next token is the first token of the answer. A swap succeeds when B's top
next token is the first token of s1's answer, and pairs whose two answers start with the same token are left out.
"""
import hashlib
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch

import translatent as tl
from paper.common import ALL_MODELS, RESULTS, config

CFG = config("fact_fitted_rotation")
MODELS = {**ALL_MODELS, **config("models")["attached"], **config("models")["fact_rotation"]}
OUT = RESULTS / "appendix/fact_fitted_rotation"
REPORTED = {(a, b): (s, r) for a, b, s, r in CFG["reported_pairs"]}


def load(name, device="cuda"):
    """Tokenizer, model (bfloat16, eval) and start token of one model."""
    from transformers import AutoTokenizer
    spec = MODELS[name]
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec.get("revision"))
    kwargs = dict(dtype=torch.bfloat16, device_map=device, revision=spec.get("revision"))
    if spec.get("attn"):
        kwargs["attn_implementation"] = spec["attn"]
    model = tl.load_lm(spec["hf"], **kwargs).eval()
    return tok, model, tl.start_token(tok, spec["bos"])


def pad_id(tok):
    p = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    return p[0] if isinstance(p, list) else p


def facts(folder=OUT):
    """The fact list: for each of the 16 relations, every subject with its true answer, and the relation's template.

    Each relation's template is the CounterFact prompt the pilot models answer best (pilot.py), and the 16 relations are
    those with the best such recall among relations with enough subjects and distinct answers. All of this is fixed by
    the pilot, before any swap is run.
    """
    import json
    from datasets import load_dataset
    fc = CFG["facts"]
    by_relation = defaultdict(dict)
    for r in load_dataset(fc["dataset"], split="train"):
        rw = r["requested_rewrite"]
        by_relation[rw["relation_id"]].setdefault(rw["subject"], rw["target_true"]["str"])
    pilots = [json.load(open(folder / f"pilot_{m}.json")) for m in fc["pilot_models"]]
    score = {k: float(np.mean([p[k]["recall"] for p in pilots])) for k in pilots[0]}
    best = {}
    for k, v in score.items():
        relation, template = k.split("|||")
        if relation not in best or v > best[relation][1]:
            best[relation] = (template, v)
    usable = [r for r in best if len(by_relation[r]) >= fc["min_subjects"] and len(set(by_relation[r].values())) >= fc["min_answers"]]
    out = []
    for relation in sorted(usable, key=lambda r: -best[r][1])[:fc["relations"]]:
        for subject, answer in sorted(by_relation[relation].items()):
            out.append(dict(fid=len(out), rel=relation, subject=subject, answer=answer, template=best[relation][0]))
    return out


def split_of(subject):
    """Fitting, validation or test, by a hash of the subject (60/20/20)."""
    h = int(hashlib.md5(subject.encode()).hexdigest(), 16) % 10
    first, second = CFG["split"]
    return "train" if h < first else "val" if h < second else "test"


def encode_key(tok, start, template, subject):
    """Token ids of the prompt, and the position of the subject's last token (the key)."""
    text = template.format(subject)
    a = template.index("{}")
    b = a + len(subject)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    last = max(i for i, (s, e) in enumerate(offsets) if s < b and e > a)
    if start is not None:
        ids, last = [start] + ids, last + 1
    return ids, last


def first_token(tok, answer):
    """The first token of the answer that is not only a space."""
    ids = tok(" " + answer, add_special_tokens=False)["input_ids"]
    for t in ids:
        if tok.decode([t]).strip():
            return t
    return ids[0]


def pad(batch, pad, device):
    """Right-padded ids and attention mask."""
    n = max(len(x) for x in batch)
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
    return ids.to(device), mask.to(device)


@contextmanager
def swapped(model, layer, positions, states, rows=None):
    """Replace the output of one block at one position per row (or at the given rows and positions) while open."""
    rows = torch.arange(len(positions), device=positions.device) if rows is None else rows

    def put(h):
        h = h.clone()
        h[rows, positions] = states.to(h.dtype)
        return h

    with tl.edit_block(model, layer, put):
        yield


def make_swaps(index, answers, relations, cap, seed):
    """Donor and recipient facts: same relation, answers that start with different tokens of the receiver."""
    rng = np.random.default_rng(seed)
    index = np.array(index)
    rng.shuffle(index)
    by_relation = defaultdict(list)
    for j in index:
        by_relation[relations[j]].append(j)
    donors, recipients = [], []
    for j in index:
        choices = [k for k in by_relation[relations[j]] if k != j and int(answers[k]) != int(answers[j])]
        if choices:
            donors.append(j)
            recipients.append(choices[rng.integers(len(choices))])
        if len(donors) >= cap:
            break
    return np.array(donors), np.array(recipients)


def mcnemar(x, y):
    """Exact two-sided McNemar test on paired successes."""
    from math import comb
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def depth_layers(n_blocks, fractions):
    """The block at each fraction of depth (at least block 1)."""
    return [max(1, round(f * n_blocks)) for f in fractions]
