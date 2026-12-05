# The method

## The frame

Each model m is read at one block, its output at half depth. A state h of width d enters the frame as

    u = (h - mean_m) @ read_m        read_m  = diag(t_m) Q_m / n_m           (d x K)

and leaves it as

    h = mean_m + u @ write_m         write_m = n_m Q_m^T diag(1 / t_m)       (K x d)

so that `write_m` undoes `read_m` and a state of model a becomes a state of model b as

    h_b = mean_b + (h_a - mean_a) @ read_a @ write_b

The parts, fitted on the states of each model reading the same documents:

- `mean_m`, the mean state over the fit documents.
- `t_m`, a change of units for each coordinate: `t = g^(1/2) * s^(-1/2)`, where s is the coordinate's standard deviation
  and g the gain of the normalization through which the next block reads the stream (`translatent.read_gain`). This puts
  the stream as the next block sees it, then halfway to standardized. Gains are clamped to 1/16 to 16 times their median.
- `n_m`, one scale, so that the states have mean norm 1 in the frame.
- `Q_m`, a d x K matrix from generalized Procrustes on the cross-moments of every pair of models at paired positions.
  K is 4,096, the width of the widest of the six models. Each sweep updates every model's Q in turn and the fit stops
  when no Q changes by more than 2e-3 (relative), or after 30 sweeps. Q has orthonormal rows when d <= K: Gemma 4 is
  3,840 wide and sits in a subspace of the frame. An attached model wider than K (5,120 or 8,192) gets orthonormal
  columns and is compressed into the frame.

Positions pair across tokenizers when they end at the same place in the text: each token of one model pairs with the
last token of the other that ends at or before it (`translatent.pair_positions`). Position 0 is never paired and never
used in a fit. It holds a start token, or (for Granite 4.1, which takes none) the first token, and its state is an
outlier in most models.

## The joint frame

The paper's frame adds one more rotation per model inside the frame, so that token states and passage states agree
together (`translatent.refine_joint`). Passage states are the mean state over 200-character windows. The rotations come
from generalized Procrustes on an equal mix of token and passage cross-moments, starting at the identity, for exactly
12 sweeps. This is not run to convergence (the last sweep still changes the rotations by 2 to 4%). Every result in the
paper uses this frame, so do not refit it to convergence without regenerating everything downstream. The fit on a GPU
and on a CPU gives read maps about 4% apart while translated states agree at cosine 0.9995. Use the released frame file.

## Pooling

States of several sources translate into one receiver and are averaged around the receiver's mean. Averaging shrinks
the norm where the sources disagree, so each position is rescaled to the mean norm of the translations it averages
(`translatent.average_sources`).

## Attaching a model

A model that took no part in the fit enters with its own mean, units and scale, and one rotation fitted against the
frame coordinates of the other models at paired positions, with those models held fixed (`translatent.attach`).

## The dictionary

One TopK sparse autoencoder (16 active features) is trained on the passage states of all six models pooled, in the
frame (`translatent.train_topk`). A feature is shared when, on held-out documents, it fires on at least 20 windows (mean
over models) and its activations correlate at 0.7 or more between every pair of models (`translatent.shared_features`).

A feature steers any model: its decoder row is a direction in the frame, and the model's write map turns it into a
direction in the model's own stream (`translatent.feature_direction`, `translatent.steering`).

## With no paired text

When no two models read the same text, each reads its own documents. The rotations start from the mean states of ten
token strings that both tokenizers produce, then are refined by matching distributions: optimal transport between
minibatches in the current frame, then Procrustes against the matched points. The seed to keep is the one with the
lowest transport cost on held-out states (`translatent.fit_unpaired`).

## Details

- Apertus has one coordinate carrying 91% of the variance, and it overflows float16 at some positions. Keep its states
  in bfloat16 or float32.
- Granite 4.1 names `<|end_of_text|>` as its start token, and prepending it degrades the model badly, so it gets none.
  Qwen3.5 and OLMo 3 have no start token at all.
- Ministral 3's tokenizer warns that its pre-tokenizer regex is wrong. Every result used it as shipped.
- Gemma 4 12B is pinned to revision `023679ed352de9bb66cc873c9009ce3482585c08`.
