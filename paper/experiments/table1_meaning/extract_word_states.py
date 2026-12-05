"""Word states for the fitted linear map of the photograph test: the state at the last token of each word of the shared
documents, at one model's frame block.

Words are runs of characters without spaces. A token belongs to the first word its characters touch. Documents are
tokenized with the tokenizer's own special tokens (then the model's start token if it has none) and run in batches of
8 with right padding, as in the original extraction. Position 0 is left out.
Writes word_states (paper/config/data.yaml): keys (document, word) and states (words x width, bfloat16).

Usage: python -m paper.experiments.table1_meaning.extract_word_states MODEL
"""
import argparse
import re

import numpy as np
import torch

import translatent as tl
from paper.common import MODELS, Log, config, load_docs, load_model, path

WORD = re.compile(r"\S+")


def word_index(text, offsets):
    """For each token, the index of the first word its characters touch, or -1."""
    char_word = np.full(len(text) + 1, -1)
    for i, m in enumerate(WORD.finditer(text)):
        char_word[m.start():m.end()] = i
    out = []
    for s, e in offsets:
        hits = char_word[s:e]
        hits = hits[hits >= 0]
        out.append(hits[0] if len(hits) else -1)
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    args = parser.parse_args()
    cfg = config("table1_meaning")["word_states"]
    log = Log()
    torch.set_grad_enabled(False)
    tok, model = load_model(args.model)
    bos = tl.start_token(tok, MODELS[args.model]["bos"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    docs = load_docs("shared")

    def encode(text):
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=cfg["max_tokens"])
        ids, offsets = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
        if bos is not None and (not ids or ids[0] != bos):
            ids, offsets = [bos] + ids, [(0, 0)] + offsets
        return ids, offsets

    keys, states = [], []
    with tl.capture(model, MODELS[args.model]["block"]) as seen:
        for s in range(0, len(docs), cfg["batch"]):
            encs = [encode(t) for t in docs[s:s + cfg["batch"]]]
            longest = max(len(ids) for ids, _ in encs)
            ids = torch.full((len(encs), longest), pad, dtype=torch.long)
            mask = torch.zeros((len(encs), longest), dtype=torch.long)
            for i, (e, _) in enumerate(encs):
                ids[i, :len(e)] = torch.tensor(e)
                mask[i, :len(e)] = 1
            model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
            for i, (e, offsets) in enumerate(encs):
                d = s + i
                h = seen["states"][i, 1:len(e)].float()
                words = torch.from_numpy(word_index(docs[d], offsets[1:])).to(h.device)
                if not (words >= 0).any():
                    continue
                n_words = int(words.max()) + 1
                keep = words >= 0
                # the last token of each word: tokens are in order, so take the largest position per word
                pos = torch.arange(int(keep.sum()), device=h.device)
                last = torch.full((n_words,), -1, device=h.device, dtype=torch.long).scatter_reduce(0, words[keep], pos, "amax")
                present = last >= 0
                keys += [(d, w) for w in present.nonzero().flatten().tolist()]
                states.append(h[keep][last[present]].to(torch.bfloat16).cpu())
    torch.save(dict(keys=np.array(keys), states=torch.cat(states)), path("word_states", make=True, model=args.model))
    log(f"{args.model}: {len(keys)} words")


if __name__ == "__main__":
    main()
