# Reproducing the paper

## Rebuilding the paper's numbers

```
pip install -e ".[paper,test]"
paper/run_all.sh                      # figure data into paper/figure_data/, tables into out/
pytest tests/test_paper_numbers.py    # every number in the main paper, checked
```

This needs no GPU and no models. The figure data and table scripts read only `results/`. `results/MANIFEST.json` gives
each file's checksum, the run it came from and the command that produced it, and `tests/test_manifest.py` checks that no
file has changed.

## Computing the results again

Each experiment folder under `paper/experiments/` lists its scripts in the order to run them. The models are on Hugging
Face (`paper/config/models.yaml`). The text is a sample of FineWeb-Edu, CounterFact and COCO (see `docs/data.md`). A full
rerun from the models takes about two days on two GPUs.

Most of that time goes into building inputs that are released: the frames, cached states, maps, passage states,
dictionaries and the steering run (`translatent fetch GROUP`, see `artifacts/README.md`). With those downloaded, each
folder's README says which steps to skip. The passage windows are not downloaded. Rebuild them from the passage states
with `build_windows joint`, `build_windows token` and `unpaired_windows`, under a minute each.

Scripts read and write the data folder set in `paper/config/data.yaml` (`artifacts/` by default, or the
`TRANSLATENT_DATA` environment variable). They write JSON results into `results/` unless given `--out` or `--out-dir`,
so to compare a rerun with the stored files, write it somewhere else.

The stored results were computed with torch 2.14.1 and transformers 5.20.2 in bfloat16. Newer versions move the
states slightly. Most numbers do not change, but tests with hard cutoffs do. With torch 2.15 and transformers 5.27
the facts of Table 1 that the source knows and the receiver does not change by a few per pair, and the table moves
by about a point (TransLatent top-1 21.1% against 21.5%). Pin the two versions above to get the stored files back.

The steering judge (Fig. 3a) reruns from the released judge cache with no network access. Leave `OPENAI_API_KEY` unset
and set `JUDGE_MAX_CALLS=0` to be sure no call is made.

Three of the six models are not bit-reproducible as receivers when stitching (OLMo 3, Ministral 3, Apertus): per-document
losses move by up to 0.02 nats from run to run, while recovery is stable to about 2e-5. Compare reruns with a tolerance.

## Checks run on the ported code

Every script in `paper/experiments/` was ported from the research code that produced the stored results. These are the
parts rerun so far with the ported code and compared with the stored files.

| Item | Script | Rerun | Outcome |
|---|---|---|---|
| Token frame | `fit_frame.py` | full fit from the cached states | read maps and means identical to the bit, write maps within 4e-8, 30 sweeps |
| Joint frame | `fit_joint.py` | full refinement | maps within 1e-5, translations at cosine 1.00000, last-sweep change 0.022 |
| Fig. 2 states | `extract_states.py` | Granite 4.1, 250 documents | token ids, offsets, states and gain identical to the bit |
| Fig. 2 linear map | `fit_linear_maps.py` | Qwen3.5 to Granite 4.1 | identical to the bit |
| Fig. 2 stitching | `stitch.py` | receiver Qwen3.5, 125 documents | identical where the conditions are batched as in the original run, within 4e-5 in recovery elsewhere |
| Fig. 2 random weights | `random_sources.py` | receiver Qwen3.5, 100 documents | identical to the bit |
| Fig. 2 intervals | `bootstrap.py` | every row | identical to 1e-12 |
| Table 1 word states | `extract_word_states.py` | Qwen3.5 and Granite 4.1 | identical to the bit |
| Table 1 word ridge | `photographs.py` | Qwen3.5 to Granite 4.1 | penalty 1.0 and validation R2 0.6026, as stored |
| Table 2 counts | `heldout.py` | every dictionary, 128 to 8,192 | identical |
| Table 2 training | `train.py` | 128 features, retrained | 127 of 128 shared and FVE 0.3261, as stored |
| Held-out model | `attach_model.py` | Qwen3.5 | agreement 0.963 against 0.961 stored, FVE ratio 0.959 against 0.959 (dictionary retrained) |
| Fig. 3a judge | `judge_steering.py` | Qwen3.5, from the cache | every score used in the figure identical (see below) |
| Fig. 4a bands | `bands.py` | receiver Qwen3.5, 60 documents | identical |
| Fig. 4b seeds | `seed_neurons.py featcorr` | Pythia 70M | 0.846 against 0.838 stored (dictionary retrained on a GPU) |
| README quick start | as written | Qwen3.5 to Granite 4.1 | runs |
| Table 1 photograph ranks | `photographs_topk.py` | every pair, from the stored (partly redacted) descriptions | every rank identical with torch 2.14.1 and transformers 5.20.2; newer versions move near-ties by 1 to 4 ranks, which leaves every Table 1 number unchanged |
| Passage windows | `build_windows.py joint` | from the released passages and frame | identical to the windows the paper used |
| Clean clone | `paper/run_all.sh`, `pytest` | fresh clone, fresh environment, Python 3.12, CPU only | every figure's data and every table built, all tests pass |
| Clean clone, from artifacts | `heldout.py` | from the staged artifacts, on a CPU | counts identical, floats within 2e-4 of the GPU run |

Two notes on these:

- In the stitching runs the original also ran one condition the paper does not use, so later batches of conditions held
  different neighbours. The model runs in bfloat16, so the batch composition moves the losses slightly. Every condition
  that shares its batch with the original is identical.
- The judge cache has 165 requests with two different cached replies. The original sent the same fluency prompt for an
  unsteered continuation 50 times at once (once per feature label), and the judge did not always answer the same way.
  This changes only the unsteered row's fluency, by 0.1 on 3 of 50 features.

Not rerun yet: the trained maps, the no-paired-text fits and VecMap, the fact and
photograph tests, feature labels, steering generation, the tree, the fine-tune and seed bands, and the neuron test.
