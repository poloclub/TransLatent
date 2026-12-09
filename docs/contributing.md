# Contributing

Three kinds of additions help most: a model, a steering vector and a dictionary of features. Once one of them is in the
frame it works with every model there. Open an issue with the matching template and we take it from there.

The frame's coordinates are the same in `frames/joint.pt` and `frames/all_models.pt`, since the six fitted models have
the same maps in both. A direction or a dictionary made with one works with the other.

## A model

Attach it as in [add_a_model.md](https://github.com/poloclub/TransLatent/blob/main/docs/add_a_model.md), or run
[notebooks/add_a_model.ipynb](https://github.com/poloclub/TransLatent/blob/main/notebooks/add_a_model.ipynb) with your
model in place of GLM-4 9B. Then open an "Add a model" issue with

- its Hugging Face id and revision
- the block you read and whether you used a start token
- the recovery tables from sections 2 and 3 of the notebook, if you ran it

We attach accepted models ourselves with the recipe used for the 14 models in the release and add them to
`frames/all_models.pt`. You do not need to send any files. We compare the new model's numbers with those of the 14
attached models. Their recovery as a receiver ranges from 0.80 to 0.94.

## A steering vector

A steering vector made on one model steers every model in the frame once it is written in frame coordinates. Make it
at the block the frame reads that model at, `frame.layer(m)`. A difference of mean states is a good start.

```python
import torch
import translatent as tl

frame = tl.Frame.load("artifacts/frames/all_models.pt")
v = ...                                    # your vector, in model m's states at block frame.layer(m)
torch.save({"direction": frame.read_direction(m, v), "frame": "all_models", "model": m,
            "label": "what it does", "strength": 4, "made_from": "how you made it"}, "my_vector.pt")
```

Anyone can then steer any model of the frame with it.

```python
x = torch.load("my_vector.pt")
v_b = frame.write_direction(b, x["direction"])
with tl.steering(model_b, frame.layer(b), v_b, strength=x["strength"]):
    out = model_b.generate(ids, max_new_tokens=60)
```

Put the file on your own Hugging Face repo and open an "Add a steering vector" issue. Give the link, what it does and
what two models of the frame write when steered with it. The neutral openers in `paper/config/fig3_steering.yaml` work
well for this. We list accepted vectors in the README.

## A dictionary

### Trained in the frame

A dictionary trained on frame coordinates is read by every model in the frame, as the paper's dictionaries are. Train
it on the states of one or more models with `tl.train_topk` and save it with what it was trained on.

```python
u = torch.cat([frame.read(m, h) for m, h in states.items()])    # frame coordinates of several models' states
d = tl.train_topk(u.to(torch.bfloat16), size=4096, k=32)
d.info = {"frame": "all_models", "models": list(states), "text": "what the models read", "unit": "tokens"}
d.save("my_dictionary.pt")
```

The paper's dictionaries were trained on the mean state of each 200-character window (`tl.window_means`) rather than
on single tokens. Either works.

To check how many features the six models share, encode their released held-out states and use
`tl.shared_features`. The windows line up across tokenizers because they are cut by characters.

```python
SIX = ["qwen35-9b", "granite41-8b", "olmo3-7b", "ministral3-8b", "apertus-8b", "gemma4-12b"]
means, counts = {}, {}
for m in SIX:
    rows = torch.load(f"artifacts/states/{m}.pt", weights_only=False, mmap=True)["ev"]
    w = [tl.window_means(frame.read(m, r["H"][1:].float()), [o[0] for o in r["offs"][1:]]) for r in rows]
    means[m], counts[m] = torch.cat([x for x, _ in w]), torch.cat([n for _, n in w])
keep = torch.stack(list(counts.values())).min(0).values >= 8        # windows with 8 tokens or more in every model
s = tl.shared_features({m: d.encode(means[m][keep]) for m in SIX})
print(int(s["shared"].sum()), "of", int(s["counted"].sum()), "features are shared by all six")
```

On these 2,215 windows the paper's 512-feature dictionary gives 363 shared features out of 445 counted. The paper's
478 of 507 comes from 12,197 held-out windows of the dictionary's own documents.

Put the file on your own Hugging Face repo and open an "Add a dictionary" issue with the link and this check.

### An SAE of one model

An SAE trained on one model of the frame can be used by the others if it reads the block the frame reads that model
at. Translate the other models' states into that model and encode them with the SAE. Its decoder directions steer the
other models through `translate_direction`.

```python
h = frame.translate("qwen35-9b", "llama31-8b", h_qwen)                  # Qwen's states as Llama states
codes = sae.encode(h)                                                    # the SAE's own encoder
v_qwen = frame.translate_direction("llama31-8b", "qwen35-9b", decoder_row * activation)
```

We tried this with Llama Scope, an SAE of Llama 3.1 8B at block 16 with 32,768 features. About half of its features
correlated at 0.5 or more between Llama's own states and the translated states of Qwen3.5 9B or GLM-4 9B, and a fifth
at 0.7 or more. A dictionary trained in the frame keeps far more of its features across models. Its decoder directions
also steer. Moved into Qwen3.5 9B and GLM-4 9B, a feature for space travel put the topic in 85% and 100% of
continuations at strength 8, without Llama ever being run. A volcano feature needed strength 16 on GLM-4 9B and barely
moved Qwen3.5 9B. So check the features you rely on.

Open an "Add a dictionary" issue with a link to the SAE, the model and block it reads, and how well its features carry
to two other models of the frame.
