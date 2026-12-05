# Data statement

## Text

All text the models read comes from FineWeb-Edu (Hugging Face `HuggingFaceFW/fineweb-edu`, ODC-By 1.0), as two local
samples released under `artifacts/corpus/`:

| Use | File | Documents |
|---|---|---|
| fitting and scoring the frame (`shared` split: even documents fit, odd documents score) | `fineweb_edu_docs.jsonl` | lines 3,000 to 3,249 |
| training the maps trained on the receiver's loss (`ccpair`) | `fineweb_more.jsonl` | lines 45,000 to 49,999 |
| one slice per model for the fit with no paired text (`own0` to `own4`) | `fineweb_more.jsonl` | 9,000 lines each, from 0 |
| the dictionary | `passage_docs.json` | 14,500 documents |

Every document is cut to 2,000 characters, at the last space so that no word is split differently by different
tokenizers. Splits are in `paper/config/data.yaml`.

## Keyword-selected documents

The dictionary corpus is 4,000 `ccpair` documents and 10,500 more FineWeb-Edu documents. 2,509 of the 14,500 (17%) were
selected on purpose by keyword for one theme, ghosts and the supernatural: at least four theme words in the first 2,000
characters. They are there so that one theme has enough data to split into finer features, for the tree in Fig. 3b.
`passage_docs.json` marks them (`theme`).

The theme does not drive the main results. A frame refitted with these documents left out gives the same translation
recovery as the paper's frame, 0.8988 in both cases (`results/main/text_numbers/theme_free_frame.json`).

## Facts

CounterFact (Hugging Face `azhx/counterfact`): the first 8,000 facts are screened, and only the true attribute of each
fact is used.

## Photographs

The first 100 photographs of COCO val2017 by file name, with their reference captions. COCO annotations are CC BY 4.0,
and the photographs keep their Flickr licenses. They are not redistributed here. Place `val2017/` and
`annotations/captions_val2017.json` under the data folder as `coco/`.

## The judge

Feature labels and steering scores come from gpt-4o-mini through the OpenAI API, and so do the short passages behind
the written-example steering directions, written from each feature's label. Requests contain only web passages from
the corpus above, model continuations and feature labels. Every reply is cached and the caches are released, so the
paper's judgements can be checked without calling the API.

## Models

The six models and the other models used are listed with their Hugging Face ids in `paper/config/models.yaml` and
`paper/config/fig4_shared_private.yaml`. Each keeps its own license.

## Removed text

Model-written text in the stored results is unfiltered. Eleven strings of it were removed and replaced by a marker.
Each file lists its removals under `redacted`. No number depends on them.

In the released steering runs, every continuation that contains a word on a fixed list (sexual terms, self-harm and
slurs) is replaced by `[removed N]`, about 0.2% of them. Each continuation file lists its removals under `redacted`. The
judge caches are keyed on the redacted text, and a judge reply that repeats such a word keeps only its rating, so every
steering score is reproduced from the released caches.
