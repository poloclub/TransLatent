"""Score the steered continuations with an LLM judge, using AxBench's concept and fluency prompts.

Each continuation is rated 0 to 2 for the concept (the feature's label) and 0 to 2 for fluency, in separate calls. The
concept judge sees the continuation without its opener, so the opener's own topic earns nothing. The fluency judge sees
opener and continuation, since a continuation alone starts mid-sentence. The rating is the text after the last
"Rating:", or 0 when it cannot be read. The score of a continuation is the harmonic mean of the two (0 when either is 0).
For every model, method and feature, the strength with the best mean score on the 10 selection openers is chosen (ties:
the lower strength), and the method is scored at that strength on the 10 test openers only.
Reported per model and method (mean over the 50 features): concept, fluency, harmonic mean, the strengths chosen, the
harmonic mean at every strength on the selection openers, and the harmonic mean as a share of the model's own direction.
Writes results/main/fig3/steering_judge.json. Replies are cached in the run folder (judge_cache.jsonl).

Usage: python -m paper.experiments.fig3_steering.judge_steering [MODEL ...] [--out FILE]
"""
import argparse
import collections
import json

import numpy as np

from paper.common import FIT_ORDER, RESULTS, config, path, save_json
from paper.experiments.fig3_steering.axbench_prompts import CONCEPT, FLUENCY
from paper.judge import MODEL, Judge


def rating(reply, count):
    """The number after the last "Rating:", or 0. count tracks [unreadable, total]."""
    count[1] += 1
    try:
        s = reply.split("Rating:")[-1].strip().split("\n")[0]
        s = s.replace("[", "").replace("]", "").strip().rstrip(".").strip('"').strip("'").strip("*").strip()
        v = float(s)
        if 0.0 <= v <= 2.0 and "Rating:" in reply:
            return v
    except ValueError:
        pass
    count[0] += 1
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--out", default=RESULTS / "main/fig3/steering_judge.json")
    args = parser.parse_args()
    cfg = config("fig3_steering")
    run = path("steering_run")
    prep = json.load(open(run / "prep.json"))
    select, test, openers = set(prep["select"]), set(prep["test"]), prep["openers"]
    judge = Judge(str(run / "judge_cache.jsonl"))
    count = [0, 0]

    def score(items):
        """items: (continuation, label, opener). Returns (concept, fluency, harmonic) for each."""
        cut = lambda t: t[: cfg["judge_chars"]]
        concept = judge.many_text([CONCEPT.format(concept=label, sentence=cut(t)) for t, label, _ in items])
        fluency = judge.many_text([FLUENCY.format(sentence=cut(o + t)) for t, _, o in items])
        out = []
        for c, f in zip(concept, fluency):
            c, f = rating(c or "", count), rating(f or "", count)
            out.append((c, f, 0.0 if c == 0 or f == 0 else 2 * c * f / (c + f)))
        return out

    results = {}
    for m in args.models or FIT_ORDER:
        gens = json.load(open(run / f"gen_{m}.json"))["gens"]
        label = lambda r: prep["heldout"][m]["labels"][r["f"]] if r["cond"] in ("ho", "hodm") else prep["labels"][r["f"]]
        steered = [r for r in gens if r["cond"] not in ("none", "prompt")]

        # choose each feature's strength on the selection openers
        chosen_from = [r for r in steered if r["o"] in select]
        cell, curve = collections.defaultdict(list), collections.defaultdict(list)
        for r, sc in zip(chosen_from, score([(r["text"], label(r), openers[r["o"]]) for r in chosen_from])):
            cell[r["cond"], r["f"], r["s"]].append(sc[2])
            curve[r["cond"], r["s"]].append(sc)
        best = {}
        for (c, f, s), v in sorted(cell.items()):
            if (c, f) not in best or np.mean(v) > best[c, f][1] + 1e-9:
                best[c, f] = (s, float(np.mean(v)))

        # score at that strength on the test openers, with the prompt ceiling and the unsteered text
        scored = [r for r in steered if r["o"] in test and best[r["cond"], r["f"]][0] == r["s"]]
        scored += [r for r in gens if r["cond"] == "prompt" and r["o"] in test]
        rows = collections.defaultdict(list)
        for r, sc in zip(scored, score([(r["text"], label(r), openers[r["o"]]) for r in scored])):
            rows[r["cond"], r["f"]].append(sc)
        none = [r for r in gens if r["cond"] == "none" and r["o"] in test]
        for k, sc in enumerate(score([(r["text"], lab, openers[r["o"]]) for lab in prep["labels"] for r in none])):
            rows["none", k // len(none)].append(sc)

        res = {}
        for c in sorted({c for c, _ in rows}):
            per_feature = {f: np.mean(v, 0) for (c_, f), v in rows.items() if c_ == c}
            arr = np.array([per_feature[f] for f in sorted(per_feature)])
            res[c] = dict(concept=float(arr[:, 0].mean()), fluency=float(arr[:, 1].mean()), harmonic=float(arr[:, 2].mean()),
                          n_features=len(per_feature), per_feature=[[round(float(x), 3) for x in per_feature[f]] for f in sorted(per_feature)])
            if (c, 0) in best:
                res[c]["curve"] = {str(s): [round(float(x), 3) for x in np.mean(v, 0)] for (c_, s), v in sorted(curve.items()) if c_ == c}
                strengths = [best[c, f][0] for f in sorted(per_feature)]
                res[c].update(strengths={str(s): strengths.count(s) for s in sorted(set(strengths))}, chosen=strengths,
                              selection_harmonic=float(np.mean([best[c, f][1] for f in sorted(per_feature)])))
        # directions carried from another model: the mean over the five sources
        for base in ("tldm", "lin"):
            sources = sorted(c for c in res if c.startswith(base + ":"))
            if sources:
                res[base] = {k: float(np.mean([res[c][k] for c in sources])) for k in ("concept", "fluency", "harmonic", "selection_harmonic")}
                res[base].update(n_features=res[sources[0]]["n_features"], per_source={c.split(":")[1]: res[c]["harmonic"] for c in sources})
        for c in res:
            ref = res.get("hodm" if c in ("ho", "hodm") else "dm", {"harmonic": float("nan")})
            res[c]["share_of_own_direction"] = res[c]["harmonic"] / max(ref["harmonic"], 1e-9)
        results[m] = res
        save_json(dict(judge=MODEL, unreadable_ratings=count[0], ratings=count[1], labels=prep["labels"], models=results), args.out)
        print(f"{m}: " + ", ".join(f"{c} {res[c]['harmonic']:.2f}" for c in ("prompt", "tl", "cc", "tldm", "lin", "dm", "rnd") if c in res), flush=True)


if __name__ == "__main__":
    main()
