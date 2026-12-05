# Figure 2: translation

How much of a receiver's next-token loss is recovered when its states at one block are replaced by another model's
states, translated through the frame. Settings are in `paper/config/fig2_translation.yaml`. Large files go to the data
folder (`paper/config/data.yaml`). Results go to `results/main/fig2/` unless `--out` says otherwise.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.fig2_translation.stitch qwen35-9b`.

## Order

| Step | Command | Writes |
|---|---|---|
| 1 | `extract_states MODEL` for each model, and `extract_states MODEL --random` for Qwen3.5 and Granite 4.1 | token states and gains |
| 2 | `fit_frame` | the token frame |
| 3 | `extract_passages MODEL` for each model | passage window means |
| 4 | `build_windows token`, then `fit_joint`, then `build_windows joint` | the joint frame and its windows |
| 5 | `fit_linear_maps --passages`, and `fit_linear_maps` | the ridge maps on paired tokens and passages, and on tokens alone |
| 6 | `train_maps SOURCE TARGET` for each of the 30 pairs | the loss-trained stitches (two models on one GPU, two passes over 1,500 documents) |
| 7 | `random_sources fit` | random-weight models attached to the frame |
| 8 | `unpaired extract MODEL` for each model, then `unpaired fit` | the no-paired-text frames, one per seed |
| 9 | `vecmap` with all 30 pairs | the VecMap maps (needs a clone of VecMap, see the script) |
| 10 | `stitch RECEIVER` for each model | `stitch/RECEIVER.json`: every single-source map, and the five sources pooled |
| 11 | `random_sources stitch RECEIVER` for each model | `stitch_random_source/RECEIVER.json` |
| 12 | `stitch RECEIVER --frame <unpaired frame> --name unp --out results/main/fig2/stitch_unpaired/RECEIVER.json` | the no-paired-text row |
| 13 | `stitch RECEIVER --maps vecmap --name vecmap --out results/main/fig2/stitch_vecmap/RECEIVER.json` | the VecMap row |
| 14 | `stitch RECEIVER --maps ridge_passages --name ridgej --out results/main/fig2/stitch_ridge_passages/RECEIVER.json` | the ridge row on token + passage states |
| 15 | `bootstrap` (CPU) | `bootstrap.json` |

Steps 1 to 9 build inputs that are released. With them downloaded (`translatent fetch frames states maps`), start at
step 10 (`translatent fetch maps` includes both ridge maps). Other items read the passage windows built in step 4.
Rebuild them from the released passage states (`translatent fetch passages`) with `build_windows token` and
`build_windows joint`, under a minute each.

## Scripts

| Script | What it does |
|---|---|
| `extract_states.py` | token states at the frame's block for the shared documents, and the next block's normalization gain |
| `fit_frame.py` | the frame on token states (one mean, units, scale and rotation per model) |
| `extract_passages.py` | the mean state of each 200-character window of the dictionary documents |
| `build_windows.py` | the windows every model shares, read into a frame and centred |
| `fit_joint.py` | one more rotation per model so token and passage states agree together (12 sweeps) |
| `fit_linear_maps.py` | the ridge baseline: ridge regression on paired tokens and passages, or on tokens alone |
| `train_maps.py` | the ceiling: a stitch trained on the receiver's loss |
| `stitch.py` | the stitching test for one receiver, every condition |
| `random_sources.py` | the random-weight control |
| `unpaired.py` | TransLatent fitted with no paired text |
| `vecmap.py` | the VecMap baseline |
| `bootstrap.py` | intervals from resampling documents |
