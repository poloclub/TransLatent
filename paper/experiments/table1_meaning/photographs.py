"""A photograph seen by a vision-language model, described by a text-only model that has never seen an image.

The source (Gemma 4, Ministral 3 or Qwen3.5, which take images) reads a COCO photograph followed by "This picture shows".
Its states at its frame block are translated into the receiver, placed after the receiver's "Text:" prefix at a run of
placeholder tokens, and the receiver writes 32 tokens greedily. Conditions (what fills the placeholders):
  omitted        nothing: the receiver continues "This picture shows" alone
  A_caption      the source's own caption (a ceiling for the judges)
  full_rot       TransLatent on the full span: the image tokens and the prompt after them
  full_ridge     the fitted linear map on the same span (fitted on word states of English text)
  full_trained   the map trained on the receiver's loss (Fig. 2)
  text_rot, text_ridge   only the prompt's positions after the image
  unrelated_rot  the previous photograph's span through the frame
None of the maps was fitted on image positions. Judges: CLIP retrieval of the right photograph among all of them from
the description, and LaBSE similarity to the photograph's COCO captions.
Writes results/main/table1/photographs/{A}__{B}.json with every description.

Usage: python -m paper.experiments.table1_meaning.photographs SOURCE TARGET [--out FILE]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, CLIPModel, CLIPProcessor

import translatent as tl
from paper.common import MODELS, RESULTS, Log, config, data, load_model, path, save_json

dev = "cuda"


class WordRidge:
    """Ridge from the source's word states to the receiver's, on words both read. The penalty is chosen on words of
    documents whose index mod 4 is 2 after fitting on those with index mod 4 is 0, then refitted on all even documents."""

    def __init__(self, a, b, penalties):
        wa, wb = torch.load(path("word_states", model=a), weights_only=False), torch.load(path("word_states", model=b), weights_only=False)
        index_a = {tuple(k): i for i, k in enumerate(wa["keys"].tolist())}
        common = [(i, index_a[tuple(k)]) for i, k in enumerate(wb["keys"].tolist()) if tuple(k) in index_a]
        rb, ra = (np.array(x) for x in zip(*common))
        doc = torch.from_numpy(wb["keys"][rb, 0]).to(dev)
        fit, train, val = doc % 2 == 0, doc % 4 == 0, doc % 4 == 2
        x, y = wa["states"][ra].float().to(dev), wb["states"][rb].float().to(dev)
        self.mx, self.my = x[fit].mean(0), y[fit].mean(0)
        xc, yc = x - self.mx, y - self.my

        def solve(rows, lam):
            c = xc[rows].T @ xc[rows]
            return torch.linalg.solve(c + lam * c.trace() / len(c) * torch.eye(len(c), device=dev), xc[rows].T @ yc[rows])

        r2 = lambda rows, w: float(1 - ((yc[rows] - xc[rows] @ w) ** 2).sum() / (yc[rows] ** 2).sum())
        self.lam = penalties[int(np.argmax([r2(val, solve(train, lam)) for lam in penalties]))]
        self.W = solve(fit, self.lam)
        self.val_r2 = r2(val, self.W)

    def __call__(self, x):
        return self.my + (x - self.mx) @ self.W


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=list(MODELS))
    parser.add_argument("target", choices=list(MODELS))
    parser.add_argument("--out")
    args = parser.parse_args()
    a, b = args.source, args.target
    cfg = config("table1_meaning")["photographs"]
    log = Log()
    torch.set_grad_enabled(False)

    coco = data(cfg["coco"])
    captions = {}
    for ann in json.load(open(coco / "annotations/captions_val2017.json"))["annotations"]:
        captions.setdefault(ann["image_id"], []).append(ann["caption"].strip())
    files = sorted(glob.glob(str(coco / "val2017/*.jpg")))[: cfg["n"]]
    images = [Image.open(f).convert("RGB") for f in files]
    image_ids = [int(os.path.basename(f).split(".")[0]) for f in files]

    spec = MODELS[a]
    proc_a = AutoProcessor.from_pretrained(spec["hf"], revision=spec.get("revision"))
    model_a = AutoModelForImageTextToText.from_pretrained(spec["hf"], revision=spec.get("revision"), dtype=torch.bfloat16, device_map=dev).eval()
    tok_b, model_b = load_model(b)
    layer_a, layer_b = MODELS[a]["block"], MODELS[b]["block"]
    bos_b = tl.start_token(tok_b, MODELS[b]["bos"])
    prefix_b = ([bos_b] if bos_b is not None else []) + tok_b(cfg["prefix"], add_special_tokens=False)["input_ids"]
    placeholder = tok_b(cfg["placeholder"], add_special_tokens=False)["input_ids"][-1]
    pad = tok_b.pad_token_id or tok_b.eos_token_id

    frame = tl.Frame.load(path("frame_joint")).to(dev)
    to_b = frame.read_maps[a] @ frame.write_maps[b]
    rot = lambda x: frame.mean[b] + (x - frame.mean[a]) @ to_b
    ridge = WordRidge(a, b, cfg["penalties"])
    w = {k: v.to(dev).float() for k, v in torch.load(path("trained", source=a, target=b)).items() if torch.is_tensor(v)}
    trained = lambda x: ((x - w["mA"]) / w["sdA"] @ w["W"] + w["c"]) * w["sdB"] + w["mB"]
    log(f"fitted linear map on word states: penalty {ridge.lam}, validation R2 {ridge.val_r2:.3f}")

    def describe(fill):
        ids = prefix_b + [placeholder] * len(fill)
        with tl.stitch(model_b, layer_b, fill, positions=list(range(len(prefix_b), len(ids)))):
            out = model_b.generate(torch.tensor([ids], device=dev), max_new_tokens=cfg["new_tokens"], do_sample=False, pad_token_id=pad)
        return tok_b.decode(out[0, len(ids):], skip_special_tokens=True)

    conds = ["omitted", "A_caption", "full_rot", "full_ridge", "text_rot", "text_ridge", "unrelated_rot", "full_trained"]
    gens = {c: [] for c in conds}
    previous = None
    image_tokens = set(proc_a.image_token_ids) if getattr(proc_a, "image_token_ids", None) else {proc_a.image_token_id}
    for i, img in enumerate(images):
        # Qwen does not wrap the image tokens itself
        marker = f"<|vision_start|>{proc_a.image_token}<|vision_end|>" if "qwen" in a else proc_a.image_token
        enc = proc_a(text=f"{marker}{cfg['prompt']}", images=img, return_tensors="pt").to(dev)
        with tl.capture(model_a, layer_a) as seen:
            model_a(**enc)
        h = seen["states"][0].float()
        ids = enc["input_ids"][0]
        is_image = torch.tensor([int(t) in image_tokens for t in ids], device=dev)
        last_image = int(is_image.nonzero()[-1])
        full, text = h[1:], h[last_image + 2:]          # after the start token; after the end-of-image token
        fills = {"full_rot": rot(full), "full_ridge": ridge(full), "text_rot": rot(text), "text_ridge": ridge(text),
                 "full_trained": trained(full)}
        if previous is not None:
            fills["unrelated_rot"] = rot(previous)
        previous = full
        for c in conds:
            if c == "omitted":
                ids_b = prefix_b + tok_b(" " + cfg["prompt"], add_special_tokens=False)["input_ids"]
                out = model_b.generate(torch.tensor([ids_b], device=dev), max_new_tokens=cfg["new_tokens"], do_sample=False, pad_token_id=pad)
                gens[c].append(tok_b.decode(out[0, len(ids_b):], skip_special_tokens=True))
            elif c == "A_caption":
                out = model_a.generate(**enc, max_new_tokens=cfg["new_tokens"], do_sample=False)
                gens[c].append(proc_a.tokenizer.decode(out[0, ids.shape[0]:], skip_special_tokens=True))
            elif c in fills:
                gens[c].append(describe(fills[c]))
            else:
                gens[c].append("")
        if i % 10 == 0:
            log(f"image {i}: source {gens['A_caption'][-1][:60]!r} | TransLatent {gens['full_rot'][-1][:60]!r}")

    clip = CLIPModel.from_pretrained(cfg["clip"]).to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained(cfg["clip"])
    features = lambda o: (o.pooler_output if hasattr(o, "pooler_output") else o[0] if isinstance(o, (tuple, list)) else o).float()
    image_emb = F.normalize(features(clip.get_image_features(**clip_p(images=images, return_tensors="pt").to(dev))), dim=-1)
    labse_tok = AutoTokenizer.from_pretrained(cfg["labse"])
    labse_model = AutoModel.from_pretrained(cfg["labse"]).to(dev).eval()

    def labse(texts):
        enc = labse_tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        return F.normalize(labse_model(**enc).pooler_output.float(), dim=-1)

    caption_emb = F.normalize(torch.stack([labse(captions[i][:5]).mean(0) for i in image_ids]), dim=-1)

    def judge(texts):
        nonempty = sum(bool(t.strip()) for t in texts)
        texts = [t if t.strip() else "." for t in texts]
        enc = clip_p(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
        s = F.normalize(features(clip.get_text_features(**enc)), dim=-1) @ image_emb.T
        ranks = (s > s.diag()[:, None]).sum(1) + 1
        s2 = labse(texts) @ caption_emb.T
        ranks2 = (s2 > s2.diag()[:, None]).sum(1) + 1
        return dict(n_nonempty=nonempty, clip_top1=float((ranks == 1).float().mean()),
                    clip_top5=float((ranks <= 5).float().mean()), clip_median_rank=float(ranks.float().median()),
                    clip_sim_own_minus_others=float((s.diag() - (s.sum(1) - s.diag()) / (len(texts) - 1)).mean()),
                    labse_top1_vs_captions=float((ranks2 == 1).float().mean()), labse_top5_vs_captions=float((ranks2 <= 5).float().mean()),
                    labse_sim_own_captions=float(s2.diag().mean()))

    res = dict(A=a, B=b, layers=[layer_a, layer_b], n_images=len(images), chance_top1=1 / len(images), chance_top5=5 / len(images),
               maps=dict(ridge=[ridge.lam, ridge.val_r2], rotation=["_final", "gsqrt"]),
               judge={c: judge(v) for c, v in gens.items() if any(t.strip() for t in v)},
               generations=[dict(image=os.path.basename(files[i]), captions=captions[image_ids[i]][:2], **{c: gens[c][i] for c in conds})
                            for i in range(len(images))], rep_penalty=1.0, pool=1, norm_match=False)
    out = args.out or RESULTS / "main/table1/photographs" / f"{a}__{b}.json"
    save_json(res, out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
