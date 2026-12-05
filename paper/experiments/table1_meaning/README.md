# Table 1: meaning

Whether the meaning in one model's states survives translation into another: a fact the receiver does not know, and a
photograph the receiver (a text-only model) has never seen. Settings are in `paper/config/table1_meaning.yaml`. Results
go to `results/main/table1/` unless `--out` says otherwise. Both tests use the joint frame and the loss-trained stitches of
Figure 2.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.table1_meaning.facts qwen35-9b granite41-8b`.

## Order

| Step | Command | Writes |
|---|---|---|
| 1 | `facts SOURCE TARGET` for each of the 30 directed pairs | `facts/SOURCE__TARGET.json` |
| 2 | `extract_word_states MODEL` for each model, or download them (`translatent fetch word_states`) | word states for the photograph test's linear map |
| 3 | `photographs SOURCE TARGET` for Gemma 4, Ministral 3 and Qwen3.5 into Granite 4.1, OLMo 3 and Apertus | `photographs/SOURCE__TARGET.json` |
| 4 | `photographs_topk` (CPU) | `photographs_topk.json`: retrieval ranks for every description |

The facts come from CounterFact (`azhx/counterfact` on Hugging Face). The photographs are the first 100 of COCO
val2017, with their captions, placed under the data folder as set in the config.

## Scripts

| Script | What it does |
|---|---|
| `facts.py` | finds facts the source knows and the receiver does not, and tests whether the source's states carry them |
| `photographs.py` | a vision-language model sees a photograph, and a text-only model describes it from the translated states |
| `photographs_topk.py` | CLIP retrieval ranks of every stored description |
| `extract_word_states.py` | the state at the last token of each word, for the photograph test's ridge map |

The ridge map (token states) differs between the two tests on purpose, to match the runs in the paper: the fact test fits it on
every paired token of the fit documents (as in Figure 2), the photograph test on the last token of each word.
