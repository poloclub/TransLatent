"""Numbers quoted in the text of the paper that are not in a table or figure.

Usage: python -m paper.tables.text_numbers
"""
import numpy as np

from paper.common import MODELS, ORDER, result
from paper.figure_data.fig2 import PAIRS, recovery

FRAME_WIDTH = 4096
ATTACHED = "main/text_numbers/attached_models"

def held_out_model():
    """A model left out of the dictionary attaches to the five-model frame by one rotation. Mean over the six models."""
    runs = [result(f"main/table2/attach/{m}.json")["methods"]["rot_fiveframe"] for m in ORDER]
    return dict(agreement=float(np.mean([r["agree07"] for r in runs])),
                fve_ratio=float(np.mean([r["fve_own_over_dedicated"] for r in runs])))


def theme_free_frame():
    """Mean recovery over the 30 pairs, with and without the passages selected by keyword for one theme."""
    s = result("main/text_numbers/theme_free_frame.json")
    return dict(joint=s["joint"]["mean"], theme_free=s["notheme"]["mean"], difference=s["notheme minus joint"]["mean_diff"])


def left_out_model():
    """Mean recovery when the receiver or the source was left out of the frame fit and attached afterwards."""
    out = {}
    for key in ("hub_gsqrt", "loorcv", "loosrc"):
        out[key] = float(np.mean([recovery(result(f"main/text_numbers/left_out_model/{b}.json")["per_doc_loss"], f"{key}:{a}")
                                  for a, b in PAIRS]))
    return dict(all_six=out["hub_gsqrt"], receiver_left_out=out["loorcv"], source_left_out=out["loosrc"])


def frames():
    """Held-out cosine and recovery of the token-only, joint and passage-only fits (§4.1)."""
    cos = result("main/text_numbers/frames/cosines.json")
    fits = {"token-only": "0.0", "joint": "0.5", "passage-only": "1.0"}     # keys are the weight on passage states
    out = {f: dict(token=cos[w]["token"], passage=cos[w]["passage"]) for f, w in fits.items()}
    tf = result("main/text_numbers/theme_free_frame.json")
    out["token-only"]["recovery"] = tf["token-only"]["mean"]
    out["joint"]["recovery"] = tf["joint"]["mean"]
    out["passage-only"]["recovery"] = result("main/text_numbers/frames/passage_only.json")["frames"]["passage_only"]["mean"]
    return out


def unpaired_seeds():
    """Recovery of the frame fitted with no paired text, for each of its five seeds (§4.2.2). Seed 1 is drawn in Fig. 2."""
    out = {}
    for seed in range(5):
        folder = "main/fig2/stitch_unpaired" if seed == 1 else f"main/fig2/stitch_unpaired_seeds/seed{seed}"
        out[seed] = float(np.mean([recovery(result(f"{folder}/{b}.json")["per_doc_loss"], f"unp:{a}") for a, b in PAIRS]))
    return out


def round_trip():
    """What survives A to B and back (§4.2.1).

    variance: share of the source state's variance kept after A to B to A, on the 20 pairs of equal width.
    recovery: one-way recovery, and recovery after A to B to A to B, over the 30 pairs.
    inverse_worse: pairs in which the inverse of a fitted B to A map, used for A to B, does worse than the mean state.
    """
    s = result("main/text_numbers/round_trip/summary.json")["variants"]
    variance = {m: s[k]["equal_width_20"]["fve"] for m, k in (("translatent", "hub"), ("ridge", "ridge"), ("trained", "trainedu"))}
    losses = {b: result(f"main/text_numbers/round_trip_recovery/{b}.json")["per_doc_loss"] for b in ORDER}
    rec = {}
    for m, one, back in (("translatent", "hub_gsqrt", "hub3"), ("ridge", "ridge", "ridge3"), ("ridge_passages", "ridgej", "ridgej3"),
                         ("trained", "trainedu", "trained3")):
        rec[m] = dict(one_way=float(np.mean([recovery(losses[b], f"{one}:{a}") for a, b in PAIRS])),
                      round_trip=float(np.mean([recovery(losses[b], f"{back}:{a}") for a, b in PAIRS])))
    worse = {}
    for m, key in (("ridge", "ridgeinv"), ("trained", "trainedinv")):
        inv = {b: result(f"main/text_numbers/inverse_maps/{m}_{b}.json")["per_doc_loss"] for b in ORDER}
        worse[m] = sum(recovery(inv[b], f"{key}:{a}") < 0 for a, b in PAIRS)
    return dict(variance=variance, recovery=rec, inverse_worse=worse, pairs=len(PAIRS))


def geometry():
    """How the pairwise maps bend the space, in each model's unit-scaled coordinates (§4.2.1).

    neighbors: share of a state's ten nearest neighbours that are still its nearest after the map, mean over pairs.
    stretch: ratio of the map's largest to smallest singular value, median over pairs.
    """
    g = result("main/text_numbers/geometry.json")
    out = {}
    for m, key in (("translatent", "hub"), ("ridge", "ridge"), ("ridge_passages", "ridgej"), ("trained", "trainedu")):
        maps = [v for k, v in g.items() if k.split(":")[0] == key]
        out[m] = dict(neighbors=float(np.mean([v["unit"]["nn10"] for v in maps])),
                      stretch=float(np.median([v["sv_ratio_unit"] for v in maps])), pairs=len(maps))
    return out


def fitted_entries():
    """Entries of the 30 pairwise maps against TransLatent's six maps into the frame."""
    width = {m: MODELS[m]["width"] for m in ORDER}
    return dict(pairwise=sum(width[a] * width[b] for a, b in PAIRS), translatent=sum(w * FRAME_WIDTH for w in width.values()))


def attached_models():
    """The 14 models attached to the frozen six-model frame (§4.2.2 and §4.3.2).

    as_source: the model's states written into each of the six, mean over the six.
    as_receiver: each of the six written into the model, mean over the six.
    pooled: the six models' states averaged in the frame and written into the model (not run for the two largest).
    features: share of the 507 active features of the frozen dictionary that agree at 0.7 with all six.
    """
    out = {}
    for m in result(f"{ATTACHED}/summary.json")["models"]:
        rcv = result(f"{ATTACHED}/{m}/stitch_rcv.json")["masks"]["all6"]["per_doc_loss"]
        src = [result(f"{ATTACHED}/{m}/stitch_src_{b}.json")["masks"]["fig2x"]["per_doc_loss"] for b in ORDER]
        d = result(f"{ATTACHED}/{m}/dict.json")
        out[m] = dict(as_source=float(np.mean([recovery(l, f"hub_gsqrt:{m}") for l in src])),
                      as_receiver=float(np.mean([recovery(rcv, f"hub_gsqrt:{a}") for a in ORDER])),
                      features=d["agree_all_six"] / d["counted"], pooled=None)
        try:
            pool = result(f"{ATTACHED}/{m}/pool_rcv.json")["masks"]["all6"]["per_doc_loss"]
        except FileNotFoundError:
            continue
        out[m]["pooled"] = recovery(pool, "pool:all6")
    return out


def numbers():
    return dict(held_out_model=held_out_model(), theme_free_frame=theme_free_frame(), left_out_model=left_out_model(),
                frames=frames(), unpaired_seeds=unpaired_seeds(), round_trip=round_trip(), geometry=geometry(),
                fitted_entries=fitted_entries(), attached_models=attached_models(), fig2_intervals=result("main/fig2/bootstrap.json"))


def main():
    n = numbers()
    h = n["held_out_model"]
    print(f"Held-out model, attached by rotation: agreement {h['agreement']:.3f}, FVE ratio {h['fve_ratio']:.3f}")
    t = n["theme_free_frame"]
    print(f"Theme-free frame: recovery {t['theme_free']:.4f} against {t['joint']:.4f} (difference {t['difference']:+.5f})")
    lo = n["left_out_model"]
    print(f"Left-out model: all six {lo['all_six']:.3f}, receiver left out {lo['receiver_left_out']:.3f}, "
          f"source left out {lo['source_left_out']:.3f}")
    for f, v in n["frames"].items():
        print(f"Fit on {f} states: held-out cosine {v['token']:.2f} for tokens, {v['passage']:.2f} for passages; recovery {v['recovery']:.3f}")
    u = n["unpaired_seeds"]
    print("No paired text, five seeds: " + ", ".join(f"{v:.3f}" for v in u.values()) + f" (seed 1 in Fig. 2), "
          f"paired token-only fit {n['frames']['token-only']['recovery']:.3f}")
    rt = n["round_trip"]
    print("Variance kept after A to B to A, 20 equal-width pairs: " + ", ".join(f"{m} {v:.3f}" for m, v in rt["variance"].items()))
    print("Recovery one way, then after A to B to A to B: " + ", ".join(f"{m} {v['one_way']:.3f} to {v['round_trip']:.3f}" for m, v in rt["recovery"].items()))
    print("Inverse map worse than the mean state: " + ", ".join(f"{m} {v} of {rt['pairs']}" for m, v in rt["inverse_worse"].items()))
    print("Geometry in unit-scaled coordinates: " + ", ".join(f"{m} neighbours {v['neighbors']:.2f} stretch {v['stretch']:.0f}"
                                                               for m, v in n["geometry"].items()))
    e = n["fitted_entries"]
    print(f"Fitted entries: 30 pairwise maps {e['pairwise'] / 1e6:.0f}M, TransLatent {e['translatent'] / 1e6:.0f}M")
    a = n["attached_models"]
    mean = lambda k, ms=a: float(np.mean([a[m][k] for m in ms if a[m][k] is not None]))
    pooled = [m for m in a if a[m]["pooled"] is not None]
    print(f"Attached models ({len(a)}): as source {mean('as_source'):.3f}, as receiver {mean('as_receiver'):.3f}, "
          f"both {(mean('as_source') + mean('as_receiver')) / 2:.3f}; features shared {mean('features'):.3f} "
          f"({mean('features', [m for m in a if m != 'smollm2-135m']):.3f} without SmolLM2 135M); "
          f"pooled six {mean('pooled'):.3f} against one source {mean('as_receiver', pooled):.3f} ({len(pooled)} models)")
    for m, v in a.items():
        pooled_text = f"{v['pooled']:.3f}" if v["pooled"] is not None else "  -  "
        print(f"  {m:24s} source {v['as_source']:.3f} receiver {v['as_receiver']:.3f} pooled {pooled_text} features {v['features']:.3f}")
    print("Fig. 2, 95% intervals from resampling documents:")
    for row, v in n["fig2_intervals"].items():
        print(f"  {row:44s} {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")


if __name__ == "__main__":
    main()
