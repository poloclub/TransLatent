"""The published baseline with no paired text: VecMap (Artetxe et al., 2018), unsupervised.

Each model's "vocabulary" is its mean state per token string over its own documents (the same states as unpaired.py), in
the frame's units, rows of unit length, most frequent first. VecMap sees the two vocabularies as two bags of vectors and is
never told which strings the tokenizers share. Its output is whitened, so the rotation used here comes from Procrustes on
the mutual nearest neighbours (CSLS) of its output. When the widths differ, both sides work in the top principal
directions of their vocabularies and the rotation is lifted back.
Writes the vecmap file for each directed pair (paper/config/data.yaml), in the form stitch.py --maps reads.

VecMap is GPL-3.0 licensed and is not included. Clone https://github.com/artetxem/vecmap and set vecmap.code in
paper/config/fig2_translation.yaml to its folder.

Usage: python -m paper.experiments.fig2_translation.vecmap SOURCE TARGET [SOURCE TARGET ...]
Score with: python -m paper.experiments.fig2_translation.stitch RECEIVER --maps vecmap --name vecmap
                --out results/main/fig2/stitch_vecmap/RECEIVER.json
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer

import translatent as tl
from paper.common import FIT_ORDER, Log, MODELS, REPO, config, path

dev = "cuda"


def unit_rows(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def vocabulary(m, min_count, size, chunk=65536):
    """Mean state per token string in the frame's units, most frequent first, with the model's mean, units and scale."""
    tok = AutoTokenizer.from_pretrained(MODELS[m]["hf"], revision=MODELS[m].get("revision"))
    s = torch.load(path("own_states", model=m), weights_only=False)
    x, ids = s["x"].to(dev), s["ids"].to(dev)
    n, d = x.shape
    rows = lambda i: x[i:i + chunk].float()
    mean = (sum(rows(i).double().sum(0) for i in range(0, n, chunk)) / n).float()
    std = (sum(((rows(i) - mean).double() ** 2).sum(0) for i in range(0, n, chunk)) / (n - 1)).sqrt().float()
    t = tl.units(std, torch.load(path("gains", model=m))["gain"].to(dev))
    scale = float(sum(((rows(i) - mean) * t).norm(dim=1).double().sum() for i in range(0, n, chunk)) / n)
    uniq, inv, cnt = ids.unique(return_inverse=True, return_counts=True)
    sums = torch.zeros(len(uniq), d, device=dev)
    for i in range(0, n, chunk):
        sums.index_add_(0, inv[i:i + chunk], rows(i))
    means = sums / cnt[:, None]
    keep = cnt >= min_count
    strings = [w.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n") for w in tok.convert_ids_to_tokens(uniq[keep].tolist())]
    # one row per string: the token id seen most often
    best = {}
    for i, (w, c) in enumerate(zip(strings, cnt[keep].tolist())):
        if w not in best or c > best[w][1]:
            best[w] = (i, c)
    order = sorted(best, key=lambda w: -best[w][1])[:size]
    z = (means[keep][[best[w][0] for w in order]] - mean) * t
    return dict(keys=order, V=unit_rows(z), mean=mean, t=t, scale=scale)


def write_vec(file, names, z):
    with open(file, "w") as f:
        f.write(f"{len(names)} {z.shape[1]}\n")
        for w, row in zip(names, z.cpu().numpy()):
            f.write(f"{w} " + " ".join(f"{x:.5f}" for x in row) + "\n")


def read_vec(file):
    with open(file) as f:
        n, d = map(int, f.readline().split())
        out = np.zeros((n, d), dtype=np.float32)
        for i, line in enumerate(f):
            out[i] = np.array(line.split(" ", 1)[1].split(), dtype=np.float32)
    return torch.from_numpy(out).to(dev)


def csls_dictionary(x, z, k=10, batch=2048):
    """Mutual nearest neighbours under CSLS with k neighbours, between the rows of x and z."""
    x, z = unit_rows(x), unit_rows(z)
    rx = torch.cat([(x[s:s + batch] @ z.T).topk(k, 1).values.mean(1) for s in range(0, len(x), batch)])
    rz = torch.cat([(z[s:s + batch] @ x.T).topk(k, 1).values.mean(1) for s in range(0, len(z), batch)])
    fw = torch.cat([(2 * x[s:s + batch] @ z.T - rx[s:s + batch, None] - rz[None]).argmax(1) for s in range(0, len(x), batch)])
    bw = torch.cat([(2 * z[s:s + batch] @ x.T - rz[s:s + batch, None] - rx[None]).argmax(1) for s in range(0, len(z), batch)])
    keep = (bw[fw] == torch.arange(len(x), device=dev)).nonzero()[:, 0]
    return keep, fw[keep]


def fit_pair(va, vb, code, seed, log_file):
    """Rotation Q (d_a x d_b) with z_a @ Q close to z_b, and the size of the dictionary it came from."""
    keys_a, keys_b = va["keys"], vb["keys"]
    dc = min(va["V"].shape[1], vb["V"].shape[1])
    basis = lambda v: torch.eye(dc, device=dev) if v.shape[1] == dc else torch.linalg.svd(v - v.mean(0), full_matrices=False)[2][:dc]
    pa, pb = basis(va["V"]), basis(vb["V"])
    za, zb = unit_rows(va["V"] @ pa.T), unit_rows(vb["V"] @ pb.T)
    # VecMap reads text files: shared strings get one name so nothing else about them differs, the rest unique names
    pos_a, pos_b = {k: i for i, k in enumerate(keys_a)}, {k: i for i, k in enumerate(keys_b)}
    names_a = [f"s{i}" if k in pos_b else f"a{i}" for i, k in enumerate(keys_a)]
    names_b = [f"s{pos_a[k]}" if k in pos_a else f"b{i}" for i, k in enumerate(keys_b)]
    with tempfile.TemporaryDirectory() as tmp:
        write_vec(f"{tmp}/src.vec", names_a, za)
        write_vec(f"{tmp}/trg.vec", names_b, zb)
        torch.cuda.empty_cache()   # VecMap runs in a child process that needs the memory
        with open(log_file, "w") as lf:
            subprocess.run([sys.executable, f"{code}/map_embeddings.py", "--unsupervised", "--cuda", "--seed", str(seed),
                            f"{tmp}/src.vec", f"{tmp}/trg.vec", f"{tmp}/src_out.vec", f"{tmp}/trg_out.vec"],
                           check=True, stdout=lf, stderr=subprocess.STDOUT)
        i, j = csls_dictionary(read_vec(f"{tmp}/src_out.vec"), read_vec(f"{tmp}/trg_out.vec"))
    w = tl.frame.polar(pb.T @ tl.frame.polar(zb[j].T @ za[i]) @ pa)       # d_b x d_a, lifted back to full width
    return tl.frame.polar(w.T.double()).float(), len(i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", nargs="+", help="source and target, repeated")
    args = parser.parse_args()
    cfg = config("fig2_translation")["vecmap"]
    log = Log()
    torch.set_grad_enabled(False)
    code = cfg["code"] if os.path.isabs(cfg["code"]) else REPO / cfg["code"]
    order = FIT_ORDER
    pairs = list(zip(args.pairs[::2], args.pairs[1::2]))
    # each unordered pair is fitted once, in the fit order, and the reverse direction is the transpose
    fits = sorted({tuple(sorted(p, key=order.index)) for p in pairs}, key=lambda p: (order.index(p[0]), order.index(p[1])))
    vocab = {m: vocabulary(m, cfg["min_count"], cfg["vocab"]) for m in sorted({m for p in fits for m in p}, key=order.index)}
    for a, b in fits:
        q, size = fit_pair(vocab[a], vocab[b], code, cfg["seed"], path("vecmap", make=True, source=a, target=b).with_suffix(".log"))
        for x, y, r in ((a, b, q), (b, a, q.T.contiguous())):
            if (x, y) in pairs:
                vx, vy = vocab[x], vocab[y]
                w = (vx["t"] / vx["scale"])[:, None] * r * (vy["scale"] / vy["t"])[None, :]
                torch.save(dict(W=w.cpu(), mx=vx["mean"].cpu(), my=vy["mean"].cpu(), dictionary=size),
                           path("vecmap", make=True, source=x, target=y))
        log(f"{a} and {b}: dictionary of {size} pairs")


if __name__ == "__main__":
    main()
