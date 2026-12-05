"""A model that neither the frame nor the dictionary saw, attached afterwards.

For a held-out model h:
  frame  a frame of the other five, fitted like the joint frame (token and passage cross-moments, in the joint frame's
         units), and h attached by one Procrustes step with the five held fixed
  data   the dictionary's passage windows, put back in each model's own units (exact, since the joint frame's rotations
         have orthonormal rows) and rotated into the five-model frame
  dict   a TopK dictionary trained on the five models' training windows
Ways of reading h into that dictionary, all scored on held-out windows:
  rot         the attached rotation (the paper's way; no passage pairs)
  linear      least squares from h to the mean frame coordinate of the five on the same training windows
  procrustes  an orthogonal map and one scale, fitted the same way
  trained     a new encoder and decoder for h, trained against the frozen dictionary's codes of the five
  dedicated   a dictionary trained on h alone: the reconstruction ceiling, not an attachment
Scores: agree07 (share of features whose activation on h correlates at 0.7 or more with every one of the five), and the
variance of h's own held-out coordinates explained, also as a ratio to the dedicated dictionary. The same rotation in the
six-model frame (fitted with h, dictionary without it) is reported as rot_sixframe.
Writes results/main/table2/attach/h.json.

Usage: python -m paper.experiments.table2_dictionary.attach_model MODEL [MODEL ...] [--out-dir DIR]
"""
import argparse
import itertools

import torch

import translatent as tl
from paper.baselines import topk
from paper.common import FIT_ORDER, RESULTS, Log, config, path, save_json

dev = "cuda"


def agreement(act_h, act_rest):
    """How well h's activations agree with each of the five, for features that fire among the five."""
    fires = torch.stack([(a > 0).float().mean(0) for a in act_rest.values()]).mean(0) > 1e-4
    corr = tl.dictionary.correlation
    weakest = torch.stack([corr(act_h, a) for a in act_rest.values()]).min(0).values
    among = torch.stack([corr(act_rest[a], act_rest[b]) for a, b in itertools.combinations(act_rest, 2)]).min(0).values
    return dict(agree07=float((weakest[fires] >= 0.7).float().mean()), cmin_median=float(weakest[fires].median()),
                agree07_among_five=float((among[fires] >= 0.7).float().mean()), n_fire=int(fires.sum()))


def fve(x, x_hat):
    x, x_hat = x.to(dev).float(), x_hat.to(dev).float()
    return float(1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())


def least_squares(x, y, lam):
    """y ~ x A + c with a small relative ridge penalty."""
    mx, my = x.mean(0), y.mean(0)
    g = ((x - mx).T @ (x - mx)).double()
    g += lam * torch.trace(g) / len(g) * torch.eye(len(g), device=dev, dtype=torch.float64)
    a = torch.linalg.solve(g, ((x - mx).T @ (y - my)).double()).float()
    return a, my - mx @ a


def encode(d, u, chunk=32768):
    return torch.cat([d.encode(u[i:i + chunk].to(dev).float()) for i in range(0, len(u), chunk)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("held", nargs="+", choices=FIT_ORDER)
    parser.add_argument("--out-dir", default=RESULTS / "main/table2/attach")
    args = parser.parse_args()
    cfg = config("table2_dictionary")
    acfg, k = cfg["attach"], cfg["dictionary"]["k"]
    log = Log()
    torch.set_grad_enabled(False)

    joint = tl.Frame.load(path("frame_joint"))
    unit = {m: joint.read_maps[m].norm(dim=1) for m in FIT_ORDER}                 # t / n for each coordinate
    rot6 = {m: joint.read_maps[m] / unit[m][:, None] for m in FIT_ORDER}          # d_m x 4096, orthonormal rows

    # token cross-moments in each model's own units, normalized by their norms
    states = {m: torch.load(path("states", model=m), weights_only=False)["fit"][: acfg["fit_documents"]] for m in FIT_ORDER}
    cross = {}
    for a, b in itertools.combinations(FIT_ORDER, 2):
        xa, xb = [], []
        for ra, rb in zip(states[a], states[b]):
            ia, ib = tl.pair_positions(ra["offs"], rb["offs"])
            xa.append(ra["H"][ia])
            xb.append(rb["H"][ib])
        va = ((torch.cat(xa).float() - joint.mean[a]) * unit[a]).to(dev)
        vb = ((torch.cat(xb).float() - joint.mean[b]) * unit[b]).to(dev)
        cross[a, b] = (va.T @ vb).double() / (va.norm() * vb.norm()).double()
    del states

    windows = torch.load(path("windows_joint"), weights_only=False, mmap=True)
    train = windows["tr"].bool()
    test = ~train
    own = {m: windows["Z"][m] @ rot6[m].T for m in FIT_ORDER}                    # each model's own units, centred
    six = {m: windows["Z"][m] for m in FIT_ORDER}
    train_rows = train.nonzero().flatten()
    for a, b in itertools.combinations(FIT_ORDER, 2):
        pas = tl.frame._normalized_cross(own[a][train_rows], own[b][train_rows], dev)
        cross[a, b] = (1 - acfg["weight"]) * cross[a, b] + acfg["weight"] * pas
        cross[b, a] = cross[a, b].T
    log("cross-moments done")

    for h in args.held:
        rest = [m for m in FIT_ORDER if m != h]
        res = dict(held_out=h, n_windows=len(train), n_train=int(train.sum()), n_test=int(test.sum()), methods={})
        for frame_name in ("five", "six"):
            if frame_name == "five":
                q, done, change = tl.generalized_procrustes(cross, rest, joint.width, reference=rest[0], sweeps=acfg["sweeps"], tol=acfg["tol"])
                q[h] = tl.frame.polar(sum(cross[h, o] @ q[o] for o in rest))   # attached, the five held fixed
                q = {m: v.float().cpu() for m, v in q.items()}
                frame = {m: own[m] @ q[m] for m in FIT_ORDER}
                log(f"[{h}] five-model frame: {done} sweeps, last change {change:.4f}")
            else:
                q, frame = rot6, six
            x = torch.cat([frame[o][train] for o in rest]).to(dev).to(torch.bfloat16)
            d = tl.train_topk(x, acfg["size"], k=k).to(dev)
            del x
            act_test = {o: encode(d, frame[o][test]) for o in rest}
            act_h = encode(d, frame[h][test])
            r = agreement(act_h, act_test)
            recon = d.decode(act_h)
            r["fve_frame"] = fve(frame[h][test], recon)
            r["fve_own"] = fve(own[h][test], recon @ q[h].to(dev).T)
            all_acts = {o: encode(d, frame[o]) for o in FIT_ORDER}
            r_all = agreement(all_acts[h], {o: all_acts[o] for o in rest})
            r["agree07_all_windows"], r["agree07_among_five_all_windows"] = r_all["agree07"], r_all["agree07_among_five"]
            del all_acts
            res["methods"][f"rot_{frame_name}frame"] = r
            log(f"[{h}] rotation, {frame_name}-model frame: agree {r['agree07']:.3f}, FVE own {r['fve_own']:.3f}")
            if frame_name == "six":
                break

            # maps fitted on paired passages, into the five-model frame
            vh_train, vh_test = own[h][train].to(dev).float(), own[h][test].to(dev).float()
            mean_train = sum(frame[o][train].to(dev).float() for o in rest) / len(rest)
            a_map, c = least_squares(vh_train, mean_train, acfg["ridge"])
            b_map, c2 = least_squares(vh_train @ a_map + c, vh_train, acfg["ridge"])   # back into h's own units
            act = d.encode(vh_test @ a_map + c)
            r = agreement(act, act_test)
            r["fve_own"] = fve(vh_test, d.decode(act) @ b_map + c2)
            res["methods"]["linear"] = r
            qp = tl.frame.polar(vh_train.T @ mean_train)
            s = float((vh_train @ qp * mean_train).sum() / (vh_train @ qp).pow(2).sum())
            act = d.encode(s * vh_test @ qp)
            r = agreement(act, act_test)
            r["fve_own"] = fve(vh_test, d.decode(act) @ qp.T / s)
            res["methods"]["procrustes"] = r
            log(f"[{h}] linear agree {res['methods']['linear']['agree07']:.3f}, Procrustes agree {r['agree07']:.3f}")

            # a new encoder and decoder for h, trained against the frozen dictionary's codes of the five
            target = sum(encode(d, frame[o][train]) for o in rest) / len(rest)
            target_norm = float(target.pow(2).sum(1).mean())
            var_h = float(((vh_train - vh_train.mean(0)) ** 2).sum(1).mean())
            w_enc = (a_map @ d.We.T).clone().requires_grad_(True)
            b_enc = ((c - d.b) @ d.We.T + d.c).clone().requires_grad_(True)
            w_dec = (d.Wd @ b_map).clone().requires_grad_(True)
            b_dec = (d.b @ b_map + c2).clone().requires_grad_(True)
            opt = torch.optim.Adam([w_enc, b_enc, w_dec, b_dec], lr=cfg["dictionary"]["lr"])
            g = torch.Generator().manual_seed(0)
            batch = cfg["dictionary"]["batch"]
            with torch.enable_grad():
                for _ in range(acfg["encoder_epochs"]):
                    perm = torch.randperm(len(vh_train), generator=g).to(dev)
                    for i in range(max(1, len(vh_train) // batch)):
                        ix = perm[i * batch:(i + 1) * batch]
                        f = topk(vh_train[ix] @ w_enc + b_enc, k)
                        loss = (((vh_train[ix] - (f @ w_dec + b_dec)) ** 2).sum(1).mean() / var_h
                                + ((f - target[ix]) ** 2).sum(1).mean() / target_norm)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
            act = topk(vh_test @ w_enc + b_enc, k)
            r = agreement(act, act_test)
            r["fve_own"] = fve(vh_test, act @ w_dec + b_dec)
            res["methods"]["trained"] = r
            log(f"[{h}] trained encoder agree {r['agree07']:.3f}")

            dedicated = tl.train_topk(own[h][train].to(dev).to(torch.bfloat16), acfg["size"], k=k).to(dev)
            res["methods"]["dedicated"] = dict(fve_own=fve(vh_test, dedicated.decode(dedicated.encode(vh_test))))
            del vh_train, mean_train, target
            torch.cuda.empty_cache()
        ceiling = res["methods"]["dedicated"]["fve_own"]
        for name, v in res["methods"].items():
            if "fve_own" in v and name != "dedicated":
                v["fve_own_over_dedicated"] = v["fve_own"] / ceiling
        save_json(res, f"{args.out_dir}/{h}.json")
        log(f"[{h}] written")


if __name__ == "__main__":
    main()
