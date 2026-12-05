"""Top-1, top-5 and top-10 CLIP retrieval of each photograph from its descriptions, for every condition and pair.

Re-scores the stored descriptions with the same judge as photographs.py and keeps every rank. Runs on a CPU.
A few stored descriptions were redacted (see docs/data.md). A description's rank depends only on its own text, so for
those the rank stored in results/main/table1/photographs_topk.json is kept, and the rescored file matches it.
Writes results/main/table1/photographs_topk.json.

Usage: python -m paper.experiments.table1_meaning.photographs_topk [--out FILE]
"""
import argparse
import glob

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from paper.common import RESULTS, config, data, result, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=RESULTS / "main/table1/photographs_topk.json")
    args = parser.parse_args()
    cfg = config("table1_meaning")["photographs"]
    torch.set_grad_enabled(False)
    clip = CLIPModel.from_pretrained(cfg["clip"]).eval()
    proc = CLIPProcessor.from_pretrained(cfg["clip"])
    features = lambda o: (o.pooler_output if hasattr(o, "pooler_output") else o[0] if isinstance(o, (tuple, list)) else o).float()
    stored = result("main/table1/photographs_topk.json")
    out, cache = {}, {}
    for f in sorted(glob.glob(str(RESULTS / "main/table1/photographs/*.json"))):
        r = result(f)
        gens = r["generations"]
        pair = f"{r['A']}__{r['B']}"
        redacted = {}
        for e in r.get("redacted", []):
            where, cond = e["path"].split(".")
            redacted.setdefault(cond, []).append(int(where[len("generations["):-1]))
        names = tuple(g["image"] for g in gens)
        if names not in cache:
            images = [Image.open(data(cfg["coco"], "val2017", n)).convert("RGB") for n in names]
            cache[names] = F.normalize(features(clip.get_image_features(**proc(images=images, return_tensors="pt"))), dim=-1)
        image_emb = cache[names]
        scores = {}
        for c in [k for k in gens[0] if k not in ("image", "captions")]:
            texts = [g[c] if g[c].strip() else "." for g in gens]
            enc = proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
            s = F.normalize(features(clip.get_text_features(**enc)), dim=-1) @ image_emb.T
            ranks = (s > s.diag()[:, None]).sum(1) + 1
            for i in redacted.get(c, []):
                ranks[i] = stored[pair][c]["ranks"][i]
            scores[c] = dict(top1=float((ranks == 1).float().mean()), top5=float((ranks <= 5).float().mean()),
                             top10=float((ranks <= 10).float().mean()), ranks=ranks.tolist())
        out[pair] = scores
    save_json(out, args.out)


if __name__ == "__main__":
    main()
