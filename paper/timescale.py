"""Splitting a state's context part into bands by how long its content lasts in the text."""
import torch

WINDOWS = [2, 4, 16, 64]
BANDS = ["b1", "b2", "b3", "b4", "b5"]


def running_mean(c, w):
    """The mean of the last w rows (fewer at the start), for every row of c."""
    cs = torch.cat([torch.zeros(1, c.shape[1], device=c.device), c.cumsum(0)])
    t = torch.arange(1, len(c) + 1, device=c.device)
    lo = (t - w).clamp_min(0)
    return (cs[t] - cs[lo]) / (t - lo)[:, None].float()


def bands_of(c):
    """Five bands that add up to c: b1 changes every token, b5 is the mean over the last 64 tokens."""
    s = {w: running_mean(c, w) for w in WINDOWS}
    return {"b1": c - s[2], "b2": s[2] - s[4], "b3": s[4] - s[16], "b4": s[16] - s[64], "b5": s[64]}


def token_table(ids, states):
    """A function from token ids to the mean state of each token, shrunk towards the overall mean as if one more
    occurrence of the mean had been seen (unseen tokens get the mean)."""
    mean = states.mean(0)
    uniq, inv = ids.unique(return_inverse=True)
    table = (torch.zeros(len(uniq), states.shape[1]).index_add_(0, inv, states) + mean) / \
        (torch.bincount(inv, minlength=len(uniq)).float()[:, None] + 1)
    index = {int(u): i for i, u in enumerate(uniq)}

    def lookup(token_ids, device="cpu"):
        i = torch.tensor([index.get(int(t), -1) for t in token_ids])
        out = table[i.clamp_min(0)].clone()
        out[i < 0] = mean
        return out.to(device)
    return lookup
