# A rotation fitted to facts (appendix A2.2.7)

The Plato's Key report (Hazy Research, 2026) fits a rotation and one scale between two models on the *keys* of facts
both know: the state at the last token of the subject. It tests the map by swapping a fact's key from one model into
another model's prompt about a different subject of the same relation. The report's code and fact set are not released,
so this folder reimplements its protocol. It runs the protocol on seven of the report's pairs and on our 30 pairs, and
compares the rotation with TransLatent. Settings are in `paper/config/fact_fitted_rotation.yaml`. Results go to
`results/appendix/fact_fitted_rotation/` unless `--out-dir` says otherwise. Tables M11 to M14 are printed by
`python -m paper.tables.fact_fitted_rotation`.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.appendix.fact_fitted_rotation.pairs olmo3-7b qwen35-9b --mode six --grid`.

## Order

| Step | Command | Writes | Time on one GPU |
|---|---|---|---|
| 1 | `pilot MODEL` for Llama 3.1 8B and Gemma 2 9B | `pilot_MODEL.json`: each relation's template, fixed before any swap | under a minute each |
| 2 | `extract MODEL --documents` for the six models and the report's five | each fact's key after every block, and the documents' states at every depth searched | about 2 minutes each |
| 3 | `pairs RECEIVER SOURCE ... --mode report` for the report's seven pairs | `pair_SOURCE__RECEIVER.json` | 5 to 20 minutes per pair |
| 4 | `pairs RECEIVER SOURCE ... --mode six --grid` for each of the six models, with the other five as sources | `pair_SOURCE__RECEIVER.json` | 5 to 20 minutes per pair |
| 5 | `frames` | the token frame refitted at each depth, and `frames6.json` | about 90 minutes |
| 6 | `frame_swap RECEIVER` for each of the six models | `frameswap_SOURCE__RECEIVER.json` | about a minute per receiver |
| 7 | `python -m paper.tables.fact_fitted_rotation` (CPU) | Tables M11 to M14 | seconds |

`run.sh GPU` runs steps 1 to 7 in this order on one GPU, about ten hours in all.

Step 4 reads the released joint frame, token states and both ridge maps (`translatent fetch frames states maps`). Step 2
writes about 9 GB per model (keys and document states) to the data folder (`paper/config/data.yaml`), about 100 GB for
the eleven models. These are not released, since step 2 rebuilds them quickly. The report's models are in
`paper/config/models.yaml` (`fact_rotation`). Gemma 2 runs with eager attention. Llama 3.1 and Gemma 2 are gated on
Hugging Face, so accept their licenses first.

## Methodological details

The report does not give its fact set, templates or success criterion, so these are fixed here:

- Facts are CounterFact's true facts. Its most frequent templates put the subject first ("{} is located in"), and models
  then continue with "the". So each relation uses the template that Llama 3.1 8B and Gemma 2 9B answer correctly most
  often, on 60 subjects (step 1), and the 16 relations with the best such rate are kept, among those with at least 200
  subjects and four distinct answers. That gives 10,854 facts.
- A model knows a fact when its top next token is the first token of the answer. A swap succeeds when the recipient's top
  next token is the first token of the donor fact's answer, and swaps whose two answers start with the same token are
  left out.
- Subjects are split 60/20/20 into fitting, validation and test facts by a hash of the subject.

The values the report prints for its pairs are in the settings file, read from its figure labels.

## Scripts

| Script | What it does |
|---|---|
| `protocol.py` | the shared pieces: the fact list, the split, the key's position, the swap and the choice of swaps |
| `pilot.py` | the recall of every template of every relation, to choose the templates |
| `extract.py` | each fact's key after every block, and the shared documents' states at every depth searched |
| `pairs.py` | the swap test of every map fitted on fact keys, and every map fitted on fact keys or documents tested on both the swap test and the documents |
| `frames.py` | TransLatent refitted from token positions at each depth searched |
| `frame_swap.py` | TransLatent at its best depth against the rotation at its best layers, on the same swaps |
| `run.sh` | every step in order, on one GPU |
