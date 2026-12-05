"""Paths, configs, the corpus and model loading shared by the paper's scripts."""
import json
import os
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = REPO / "out"
CONFIG = REPO / "paper" / "config"


def config(name):
    """Read paper/config/<name>.yaml."""
    with open(CONFIG / f"{name}.yaml") as f:
        return yaml.safe_load(f)


MODELS = config("models")["models"]
ORDER = list(MODELS)
NAMES = {m: spec["name"] for m, spec in MODELS.items()}
FIT_ORDER = config("models")["fit_order"]
OTHER_SIZES = config("models")["other_sizes"]
ALL_MODELS = {**MODELS, **OTHER_SIZES}
FINETUNES = config("models")["finetunes"]
DATA = config("data")


def result(path):
    """Load a JSON file under results/."""
    with open(RESULTS / path) as f:
        return json.load(f)


def data(*parts):
    """A path under the data root (TRANSLATENT_DATA, or the root in paper/config/data.yaml)."""
    root = Path(os.environ.get("TRANSLATENT_DATA") or DATA["root"])
    if not root.is_absolute():
        root = REPO / root
    return root.joinpath(*parts)


def path(key, make=False, **fill):
    """The file for one entry of paths in paper/config/data.yaml, with {model} and the like filled in.
    With make, its folder is created."""
    p = data(DATA["paths"][key].format(**fill))
    if make:
        # outputs get their own files: writing through a link would change the file it points to
        if p.is_symlink() or (p.exists() and p.stat().st_nlink > 1):
            raise FileExistsError(f"{p} is a link to another file. Write the output somewhere else.")
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name):
    """A path under out/, where figures and tables are written."""
    OUT.mkdir(exist_ok=True)
    return OUT / name


def save_json(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)


def load_docs(split):
    """The documents of one corpus split, each cut to max_chars at the last space."""
    name, first, stop = DATA["corpus"]["splits"][split]
    limit = DATA["corpus"]["max_chars"]
    docs = []
    with open(data("corpus", name)) as f:
        for i, line in enumerate(f):
            if i >= stop:
                break
            if i >= first:
                text = json.loads(line)["text"][:limit]
                # cut at the last space so no word is split differently by different tokenizers
                if len(text) == limit and " " in text:
                    text = text[: text.rfind(" ")]
                docs.append(text)
    return docs


def load_model(name, device="cuda", random_weights=False):
    """The tokenizer and model for one entry of paper/config/models.yaml, in bfloat16 and in eval mode.
    With random_weights, the weights are a fresh initialization of the same architecture (seed 0)."""
    import torch
    from transformers import AutoTokenizer
    from translatent import load_lm
    spec = ALL_MODELS[name]
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec.get("revision"))
    model = load_lm(spec["hf"], dtype=torch.bfloat16, device_map=device, revision=spec.get("revision"))
    if random_weights:
        cfg, cls = model.config, type(model)
        del model
        torch.manual_seed(0)
        model = cls(cfg).to(torch.bfloat16).to(device)
    return tok, model.eval()


def encode(tok, name, text, max_length=1023):
    """Token ids and character offsets of a document, with the model's start token if it takes one."""
    import numpy as np
    from translatent import encode as tl_encode
    ids, offsets = tl_encode(tok, text, use_start=ALL_MODELS[name]["bos"], max_length=max_length)
    return ids, np.array(offsets)


class Log:
    """Print with the seconds since start."""

    def __init__(self):
        self.t0 = time.time()

    def __call__(self, *x):
        print(f"[{time.time() - self.t0:6.0f}s]", *x, flush=True)


def write_csv(p, header, rows):
    """Write rows (sequences in the order of header) to a CSV file, rounding floats to 6 decimals."""
    import csv
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(x, 6) if isinstance(x, float) else x for x in row])
    return p
