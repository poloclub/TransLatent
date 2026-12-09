# Adding your own model to a frame

A model that was not part of the fit can be attached to a frame afterwards. The frame's models are held fixed. Your
model gets its own mean, units and scale, and one rotation fitted against their frame coordinates. Attached models
translate to and from every model in the frame and read the shared dictionary.

What you need: your model, the models of the frame (or their cached states, released as artifacts), and some text all of
them read. The paper attaches with the 125 fit documents of the `shared` split, about 45,000 tokens.

```python
import torch
import translatent as tl
from transformers import AutoTokenizer

frame = tl.Frame.load("artifacts/frames/joint.pt")

def documents(tokenizer, model, layer, texts, use_start=True):
    """(states, offsets) of each text at one block."""
    out = []
    with torch.no_grad(), tl.capture(model, layer) as seen:
        for text in texts:
            ids, offsets = tl.encode(tokenizer, text, use_start=use_start)
            model(torch.tensor([ids], device=model.device))
            out.append((seen["states"][0].float().cpu(), offsets))
    return out

texts = [...]                                   # the same documents for every model
name, repo = "my-model", "org/my-model"
tok = AutoTokenizer.from_pretrained(repo)
model = tl.load_lm(repo, dtype=torch.bfloat16, device_map="cuda")
layer = len(tl.blocks(model)) // 2              # half depth, as for the frame's models

docs = {name: documents(tok, model, layer, texts)}
# the frame's models on the same texts (or load their cached states from artifacts/states/)
for m in frame.models:
    ...                                         # docs[m] = documents(their tokenizer, model, frame.layer(m), texts)

bigger = tl.attach(frame, name, docs, gain=tl.read_gain(model, layer), layer=layer, info={"hf": repo})
bigger.save("frame_with_my_model.pt")
```

Then translate as with any model of the frame: `bigger.translate(name, "granite41-8b", h)`.

[notebooks/add_a_model.ipynb](https://github.com/poloclub/TransLatent/blob/main/notebooks/add_a_model.ipynb) runs these
steps for GLM-4 9B and then uses it with each part of the package.

Some things to check:

- Use the same start-token rule the model was trained with. If a model names an end-of-text token as its start token,
  as Granite 4.1 does, pass `use_start=False`.
- Read the model at half depth, or at the block the frame's models are read at in relative depth. The paper reads every
  model at half depth.
- If your model is narrower than 4,096, it occupies a subspace of the frame. Its own states go into the frame and back
  without loss, but translation into it keeps only the part of the frame that subspace holds, and translation out of
  it can only carry that part. A model wider than 4,096 is compressed into the frame, so its own states do not come
  back exactly.
- `paper/experiments/table2_dictionary/attach_model.py` measures how well an attached model reads the dictionary.
  In the paper a model held out of frame and dictionary agrees on 0.95 of the shared features, and the 14 models
  attached to the full frame agree on 0.85 on average.
