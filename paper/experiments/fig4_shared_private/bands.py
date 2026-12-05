"""Agreement between models, split by how long the content lasts in the text.

For receiver B and each other model as source: the context part of a state is the state minus the model's token table
(its mean state per token on the fit documents). The source's context part is translated through the joint frame and
split into five bands along the token sequence (b1 changes every token, b5 is the mean over the last 64 tokens).
Reported per band, in "extra":
  cos:{band}      cosine between the translated band and the receiver's own band, at every scored position
  nullcos:{band}  the same against the receiver's band from the previous document: the other-document floor
  var:{band}      the band's share of the source's context variance; ownvar:{band} the same for the receiver
Losses ("loss"): the receiver's loss with its token table plus the full translated context part, plus only one band, or
without one band; the same with its own context part. They are kept per class of predicted token (function word, content
word, other) and per third of context dependence (loss seeing only the last 8 tokens minus loss seeing the document).
Writes results/main/fig4/bands/B.json.

Usage: python -m paper.experiments.fig4_shared_private.bands RECEIVER [--documents N] [--out FILE]
       (the floor of Fig. 4a: --documents 20 --out results/main/fig4/bands_other_document/RECEIVER.json)
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import translatent as tl
from paper.common import FIT_ORDER, MODELS, RESULTS, Log, config, load_model, path, save_json
from paper.timescale import BANDS, bands_of, token_table

FUNCTION_WORDS = set("""the of and to a in is that for it as was with be by on not he this are or his from at which but
have an had they you were their one all we can her has there been if more when will would who so no she other its may these
what them than some him time into only do could new such our out up also two then about over after any most made those like
between many before how because through each where much should well people being very just under used now did way even must
us against same still own see both another while since without however among during too off again here part might few never
last within around less once per though thus often upon whether yet said says""".split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receiver", choices=list(MODELS))
    parser.add_argument("--documents", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = config("fig4_shared_private")["bands"]
    n_docs = args.documents or cfg["eval_documents"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"
    b = args.receiver
    sources = [a for a in FIT_ORDER if a != b]
    frame = tl.Frame.load(path("frame_joint")).to(dev)

    def table_of(states):
        rows = states["fit"]
        return token_table(torch.cat([torch.tensor(r["ids"][1:]) for r in rows]), torch.cat([r["H"][1:].float() for r in rows]))

    sb = torch.load(path("states", model=b), weights_only=False)
    table_b, eval_b = table_of(sb), sb["ev"]
    del sb
    src = {}
    for a in sources:
        sa = torch.load(path("states", model=a), weights_only=False)
        src[a] = dict(ev=sa["ev"], table=table_of(sa), to_b=frame.read_maps[a] @ frame.write_maps[b])
        del sa
    tok, model = load_model(b)
    layer = MODELS[b]["block"]
    word_class = {}

    def token_class(t):
        """0 for a function word, 1 for a content word, 2 for anything else (word pieces, digits, punctuation)."""
        if t not in word_class:
            s = tok.decode([t])
            w = s.strip().lower()
            word_class[t] = 2 if not (s[:1] in (" ", "\n") and w.isalpha()) else (0 if w in FUNCTION_WORDS else 1)
        return word_class[t]

    loss, extra, previous = {}, {}, {}
    done = 0
    for i in range(min(n_docs, len(eval_b))):
        rb = eval_b[i]
        match, ok = {}, np.ones(len(rb["ids"]), dtype=bool)
        ok[0] = False
        for a in sources:
            ia, ib = tl.pair_positions(src[a]["ev"][i]["offs"], rb["offs"])
            full = np.full(len(rb["ids"]), -1)
            full[ib] = ia
            match[a] = full
            ok &= full >= 1
        if ok.sum() < 40:
            continue
        okt = torch.from_numpy(ok).to(dev)
        pos = okt.nonzero()[:, 0]
        ids = rb["ids"]
        x = torch.tensor([ids], device=dev)
        with tl.capture(model, layer) as seen:
            logits = model(x).logits[0]
        own = seen["states"][0].float()
        target = x[0, 1:]
        rows = pos[pos < len(ids) - 1]
        token_loss = lambda lg: F.cross_entropy(lg[:-1].float(), target, reduction="none")[rows]
        native = token_loss(logits)

        # context dependence: the receiver sees only its first token and the last 8 tokens
        short = torch.stack([torch.tensor([ids[0]] + ids[max(1, p - 7):p + 1] if p >= 8 else [ids[0]] * (9 - p - 1) + ids[:p + 1],
                                          device=dev)[-9:] for p in rows.tolist()])
        short_loss = torch.cat([F.cross_entropy(model(short[s:s + 256]).logits[:, -1].float(), target[rows[s:s + 256]], reduction="none")
                                for s in range(0, len(short), 256)])
        dependence = short_loss - native
        q = torch.quantile(dependence, torch.tensor([1 / 3, 2 / 3], device=dev))
        cls = torch.tensor([token_class(int(t)) for t in target[rows].tolist()], device=dev)
        masks = {"all": torch.ones_like(native, dtype=torch.bool), "function": cls == 0, "content": cls == 1, "other": cls == 2,
                 "ctx_low": dependence <= q[0], "ctx_mid": (dependence > q[0]) & (dependence <= q[1]), "ctx_high": dependence > q[1]}

        def put(name, v):
            for group, mk in masks.items():
                loss.setdefault(name, {}).setdefault(group, []).append((float(v[mk].sum()), int(mk.sum())))
        put("native", native)
        put("short8", short_loss)

        tb = table_b([ids[p] for p in pos.tolist()], dev)
        cb = own[1:] - table_b(ids[1:], dev)
        own_bands = {k: v[pos - 1] for k, v in bands_of(cb).items()}
        conds = {"tokonly": tb}
        for band in BANDS:
            conds[f"own_only:{band}"], conds[f"own_without:{band}"] = tb + own_bands[band], tb + cb[pos - 1] - own_bands[band]
        stats = {}
        for a in sources:
            ra = src[a]["ev"][i]
            ca = ra["H"][1:].to(dev).float() - src[a]["table"](ra["ids"][1:], dev)
            ia = torch.from_numpy(match[a][ok]).to(dev) - 1
            full = ca[ia] @ src[a]["to_b"]
            conds[f"full:{a}"] = tb + full
            for band, piece in bands_of(ca).items():
                moved = piece[ia] @ src[a]["to_b"]
                conds[f"only:{band}:{a}"], conds[f"without:{band}:{a}"] = tb + moved, tb + full - moved
                stats.setdefault(f"var:{band}", []).append(float((piece[ia] ** 2).sum() / (ca[ia] ** 2).sum()))
                stats.setdefault(f"cos:{band}", []).append(float(F.cosine_similarity(moved, own_bands[band], dim=1).mean()))
                if band in previous:
                    n = min(len(moved), len(previous[band]))
                    stats.setdefault(f"nullcos:{band}", []).append(float(F.cosine_similarity(moved[:n], previous[band][:n], dim=1).mean()))
                stats.setdefault(f"ownvar:{band}", []).append(float((own_bands[band] ** 2).sum() / (cb[pos - 1] ** 2).sum()))
        previous = {k: v.clone() for k, v in own_bands.items()}

        mean_states = frame.mean[b].expand(len(own), -1).clone()
        mean_states[0] = own[0]
        with tl.stitch(model, layer, mean_states):
            put("mean", token_loss(model(x).logits[0]))
        names = list(conds)
        for s in range(0, len(names), cfg["batch"]):
            chunk = names[s:s + cfg["batch"]]
            batch = own[None].repeat(len(chunk), 1, 1)
            for k, name in enumerate(chunk):
                batch[k, okt] = conds[name]
            with tl.stitch(model, layer, batch):
                out = model(x.expand(len(chunk), -1)).logits
            for k, name in enumerate(chunk):
                put(name, token_loss(out[k]))
        for k, v in stats.items():
            extra.setdefault(k, []).append(float(np.mean(v)))
        done += 1
        if done % 10 == 1:
            log(f"document {done}: cosine by band " + " ".join(f"{band} {np.mean(extra[f'cos:{band}']):.3f}" for band in BANDS))
    out = args.out or RESULTS / "main/fig4/bands" / f"{b}.json"
    save_json(dict(B=b, sources=sources, n_docs=done, loss=loss, extra={k: float(np.mean(v)) for k, v in extra.items()}), out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
