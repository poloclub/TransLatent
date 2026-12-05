"""Choose the features to steer along and build every direction for every model.

Features: 50 drawn at random (seed 0) from the shared, labelled features of the 512-feature dictionary. The concept the
judge looks for is the feature's label. Each direction for feature f in model m is scaled to the same norm, that of the
TransLatent direction, so the strengths compare across methods. Directions ({key} in the directions file):
  tl      TransLatent: the feature's decoder row through m's write map, times its 95th-percentile activation
  dm      m's own difference of means: training windows where the feature fires (mean code over models) minus all
  tldm:s  another model s's difference of means, carried into m through the frame (thirty directed pairs in all)
  lin:s   the same direction of s, carried by a ridge map from s to m fitted on paired training windows
  cc      the crosscoder latent that correlates best with the feature, through its decoder for m
  rnd     a random direction of the frame through m's write map
  ad      (when the adapter dictionary exists) its best-matching latent, for the appendix
  ho, hodm  (when they exist) directions from a run with m held out of frame and dictionary, for the appendix
The order of directions decides how generations are batched and seeded, so it is kept as in the paper's run.
Writes prep.json and dirs_{model}.pt in the steering run folder (paper/config/data.yaml).

Usage: python -m paper.experiments.fig3_steering.prepare
"""
import itertools
import json
import random

import torch

import translatent as tl
from paper.baselines import topk
from paper.common import FIT_ORDER, RESULTS, Log, config, data, path


def main():
    cfg = config("fig3_steering")["steering"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"
    run = path("steering_run")
    run.mkdir(parents=True, exist_ok=True)
    frame = tl.Frame.load(path("frame_joint"))
    windows = torch.load(path("windows_joint"), weights_only=False, mmap=True)
    train = windows["tr"].bool()
    train_d, held_d = train.to(dev), (~train).to(dev)
    train_rows = train.nonzero().flatten()
    wdoc, widx = windows["wdoc"], windows["widx"]
    size = cfg["size"]
    d = tl.Dictionary.load(path("dictionary", frame="joint", size=size)).to(dev)

    acts = [torch.cat([d.encode(windows["Z"][m][i:i + 32768].to(dev)).half() for i in range(0, len(wdoc), 32768)]) for m in FIT_ORDER]
    mean_act = sum(a.float() for a in acts) / len(acts)
    corr = lambda a, b: tl.dictionary.correlation(a.float(), b.float())
    weakest = torch.stack([corr(acts[x][held_d], acts[y][held_d]) for x, y in itertools.combinations(range(len(acts)), 2)]).min(0).values
    shared = (torch.stack([(a[held_d] > 0).float().sum(0) for a in acts]).mean(0) >= 20) & (weakest >= 0.7)
    del acts

    labelled = {int(k): v["label"] for k, v in json.load(open(RESULTS / f"main/fig3/autointerp_{size}.json"))["per_feature"].items()
                if v["label"].strip()}
    rng = random.Random(0)
    candidates = shared.nonzero().flatten().tolist()
    rng.shuffle(candidates)
    feats = [f for f in candidates if f in labelled][: cfg["features"]]
    labels = [labelled[f] for f in feats]

    def q95(f):
        a = mean_act[train_d, f]
        return float(torch.quantile(a[a > 0].float(), 0.95)) if bool((a > 0).any()) else 1.0
    a95 = torch.tensor([q95(f) for f in feats])
    log(f"{int(shared.sum())} shared features, 50 chosen, e.g. " + "; ".join(f"{f}: {l}" for f, l in list(zip(feats, labels))[:3]))

    # each model's own difference of means, from its raw passage states
    raw = {m: torch.load(path("passages", model=m), mmap=True)["means"][wdoc, widx] for m in FIT_ORDER}
    fires = [(train_d & (mean_act[:, f] > 0)).nonzero().flatten().cpu() for f in feats]
    raw_mean = {m: raw[m][train_rows].float().mean(0) for m in FIT_ORDER}
    diff = {m: torch.stack([raw[m][p].float().mean(0) - raw_mean[m] for p in fires]) for m in FIT_ORDER}

    # the crosscoder latent that correlates best with each chosen feature, on a sample of training windows
    sample = train_rows[torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(0))[: cfg["sample"]]]
    target = mean_act[sample.to(dev)][:, feats]

    def best_latent(code):
        a = target - target.mean(0)
        a = a / a.norm(dim=0).clamp_min(1e-9)
        c = code - code.mean(0)
        c = c / c.norm(dim=0).clamp_min(1e-9)
        v, i = (c.T @ a).max(0)
        return i.cpu(), v.cpu()

    cc = {k: v.to(dev) for k, v in torch.load(path("crosscoder", size=size)).items()}
    code = torch.zeros(len(sample), cc["Wd"].shape[0], device=dev)
    for i in range(0, len(sample), 4096):
        z = torch.stack([windows["Z"][m][sample[i:i + 4096]] for m in FIT_ORDER], 1).to(dev)
        code[i:i + 4096] = topk(torch.einsum("bmd,smd->bs", z - cc["b"], cc["We"]) + cc["c"], d.k)
    cc_latent, cc_corr = best_latent(code)
    log(f"crosscoder latents: median correlation with the feature {float(cc_corr.median()):.2f}")

    adapters = data("dictionaries", "adapters", f"{size}.pt")
    ad = None
    if adapters.exists():
        ad = {k: (v.float() if torch.is_tensor(v) else v) for k, v in torch.load(adapters).items()}
        g = torch.Generator().manual_seed(ad["rot_seed"])
        rotations = [torch.linalg.qr(torch.randn(frame.width, frame.width, generator=g))[0] for _ in FIT_ORDER]
        code = torch.zeros(len(sample), ad["Wd"].shape[0], device=dev)
        for j, m in enumerate(FIT_ORDER):
            for i in range(0, len(sample), 8192):
                s_ = ((windows["Z"][m][sample[i:i + 8192]].to(dev) @ rotations[j].to(dev)) - ad["bin"][j].to(dev)) @ ad["Ain"][j].to(dev)
                code[i:i + 8192] += topk((s_ - ad["b0"].to(dev)) @ ad["We"].to(dev).T + ad["c"].to(dev), d.k) / len(FIT_ORDER)
        ad_latent, ad_corr = best_latent(code)

    random_dirs = torch.randn(cfg["features"], frame.width, generator=torch.Generator().manual_seed(0))

    def ridge(s, m):
        """Ridge map from s's raw passage states to m's, on the training windows."""
        g = torch.zeros(raw[s].shape[1], raw[s].shape[1], device=dev, dtype=torch.float64)
        b = torch.zeros(raw[s].shape[1], raw[m].shape[1], device=dev, dtype=torch.float64)
        for i in range(0, len(train_rows), 32768):
            x = raw[s][train_rows[i:i + 32768]].to(dev).float() - raw_mean[s].to(dev)
            y = raw[m][train_rows[i:i + 32768]].to(dev).float() - raw_mean[m].to(dev)
            g += (x.T @ x).double()
            b += (x.T @ y).double()
        g += cfg["ridge"] * torch.trace(g) / len(g) * torch.eye(len(g), device=dev, dtype=torch.float64)
        return torch.linalg.solve(g, b).float()

    heldout = {}
    for j, m in enumerate(FIT_ORDER):
        write = frame.write_maps[m].to(dev)
        tl_dir = (d.Wd[feats] @ write) * a95.to(dev)[:, None]
        norm = tl_dir.norm(dim=1, keepdim=True)
        scale = lambda v: (v / v.norm(dim=1, keepdim=True).clamp_min(1e-9) * norm).cpu()
        dirs = dict(tl=tl_dir.cpu(), dm=scale(diff[m].to(dev)), cc=scale(cc["Wd"][cc_latent, j].float() @ write))
        if ad is not None:
            dirs["ad"] = scale((ad["Wd"][ad_latent].to(dev) @ ad["Aout"][j].to(dev)) @ rotations[j].to(dev).T @ write)
        dirs["rnd"] = scale(random_dirs.to(dev) @ write)
        held_file = run / f"heldout_{m}.pt"
        if held_file.exists():
            h = torch.load(held_file)
            dirs.update(ho=h["tl"].float(), hodm=h["dm"].float())
            heldout[m] = dict(features=h["features"], labels=h["labels"])
        for s in FIT_ORDER:
            if s != m:
                dirs[f"tldm:{s}"] = scale(diff[s].to(dev) @ frame.read_maps[s].to(dev) @ write)
                dirs[f"lin:{s}"] = scale(diff[s].to(dev) @ ridge(s, m))
        torch.save(dirs, run / f"dirs_{m}.pt")
        log(f"{m}: {len(dirs)} directions")

    openers = cfg["openers"]
    order = list(range(len(openers)))
    random.Random(1).shuffle(order)
    half = len(openers) // 2
    prep = dict(features=feats, labels=labels, a95=a95.tolist(), openers=openers, opener_docs=None, opener_scores=None,
                select=sorted(order[:half]), test=sorted(order[half:]), strengths=cfg["strengths"],
                source={m: FIT_ORDER[i - 1] for i, m in enumerate(FIT_ORDER)},
                crosscoder=dict(latent=cc_latent.tolist(), corr=cc_corr.tolist()),
                adapters=dict(latent=ad_latent.tolist(), corr=ad_corr.tolist()) if ad is not None else None,
                heldout=heldout, shared=int(shared.sum()), opener_source="hand-written neutral openers")
    with open(run / "prep.json", "w") as f:
        json.dump(prep, f, indent=1)



if __name__ == "__main__":
    main()
