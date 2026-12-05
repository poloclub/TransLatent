"""The dictionary's passage windows in the frame fitted with no paired text.

Each model's window means are read through the no-paired-text frame into the reference model's stream (the first model of
the fit order), then put in the joint frame's units for that model. That last step is the same for every model, so it
changes the dictionary's metric and not the agreement between models. Coordinates are centred on the training windows.
The windows are those of windows_joint. Paired passages are used only to score agreement on held-out documents.
Writes windows_unpaired (paper/config/data.yaml).

Usage: python -m paper.experiments.table2_dictionary.unpaired_windows
"""
import torch

import translatent as tl
from paper.common import FIT_ORDER, Log, path, result


def main():
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = result("main/fig2/unpaired_fit.json")["blind_pick"]
    unpaired = tl.Frame.load(path("frame_unpaired", seed=seed)).to(dev)
    ref = FIT_ORDER[0]
    units = tl.Frame.load(path("frame_joint")).read_maps[ref].norm(dim=1).to(dev)
    windows = torch.load(path("windows_joint"), weights_only=False, mmap=True)
    wdoc, widx, train = windows["wdoc"], windows["widx"], windows["tr"].bool()
    z = {}
    for m in FIT_ORDER:
        x = torch.load(path("passages", model=m), mmap=True)["means"][wdoc, widx]
        to_ref = unpaired.read_maps[m] @ unpaired.write_maps[ref]
        u = torch.cat([(((x[i:i + 32768].to(dev).float() - unpaired.mean[m]) @ to_ref) * units).cpu()
                       for i in range(0, len(x), 32768)])
        z[m] = u - u[train].mean(0)
        log(f"{m}: done")
    torch.save(dict(Z=z, wdoc=wdoc, widx=widx, tr=train, is_theme=windows["is_theme"], seed=seed), path("windows_unpaired", make=True))


if __name__ == "__main__":
    main()
