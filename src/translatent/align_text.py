"""Line up token positions of two tokenizers on the same text, and group tokens into character windows."""
import numpy as np


def pair_positions(offsets_a, offsets_b):
    """Pair each token of B with the last token of A that ends at or before it.

    offsets_a, offsets_b: (n, 2) arrays of character (start, end) for each token, as returned by a tokenizer with
    return_offsets_mapping=True. Position 0 of each sequence is a start token or the first token of the document.
    It is never paired, because its state is an outlier in most models.

    Returns two integer arrays (ia, ib) of the same length: position ia[k] of A pairs with position ib[k] of B.
    A position of B pairs only when A has a token ending inside B's token or before it, and after A's position 0.
    """
    offsets_a, offsets_b = np.asarray(offsets_a), np.asarray(offsets_b)
    # the furthest character A has read by each of its positions
    end_a = offsets_a[:, 1].astype(np.int64).copy()
    end_a[0] = -1
    read_a = np.maximum.accumulate(end_a)
    # B's token may extend up to where its next token starts
    end_b = offsets_b[:, 1].astype(np.int64)
    limit = end_b.copy()
    limit[:-1] = np.minimum(end_b[:-1], offsets_b[1:, 0])
    match = np.searchsorted(read_a, limit, side="right") - 1
    ok = match >= 1
    ok[0] = False
    ib = np.nonzero(ok)[0]
    return match[ib], ib


def windows(char_starts, size=200, stride=100, count=None):
    """Assign tokens to overlapping character windows.

    Window w covers characters [w * stride, w * stride + size). A token belongs to every window that contains its first
    character. Returns (token index, window index) arrays, one entry per membership. With count, windows at or past
    count are dropped.
    """
    starts = np.asarray(char_starts, dtype=np.int64)
    tokens, wins = [], []
    for shift in range(size // stride):
        w = starts // stride - shift
        ok = w >= 0
        if count is not None:
            ok &= w < count
        tokens.append(np.nonzero(ok)[0])
        wins.append(w[ok])
    return np.concatenate(tokens), np.concatenate(wins)


def window_means(states, char_starts, size=200, stride=100, count=21):
    """Mean state of each character window and the number of tokens in it.

    states: (n, d) tensor of token states, char_starts: (n,) first character of each token.
    Returns (count, d) means and (count,) token counts. Empty windows have mean zero.
    """
    import torch
    tok, win = windows(char_starts, size, stride, count)
    tok, win = torch.as_tensor(tok, device=states.device), torch.as_tensor(win, device=states.device)
    total = torch.zeros(count, states.shape[1], device=states.device).index_add_(0, win, states[tok].float())
    n = torch.zeros(count, device=states.device).index_add_(0, win, torch.ones(len(win), device=states.device))
    return total / n.clamp_min(1)[:, None], n
