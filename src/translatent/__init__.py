"""TransLatent: translate hidden states between language models through one shared frame.

    import translatent as tl
    frame = tl.Frame.load("artifacts/frames/joint.pt")
    h_b = frame.translate("qwen35-9b", "granite41-8b", h_a)
    with tl.stitch(model_b, layer=frame.layer("granite41-8b"), states=h_b):
        loss = model_b(ids, labels=ids).loss
"""
from .align_text import pair_positions, window_means, windows
from .attach import attach
from .dictionary import Dictionary, shared_features, train_topk
from .frame import Frame, fit_frame, generalized_procrustes, refine_joint, units
from .models import blocks, capture, encode, load_lm, read_gain, start_token
from .steer import feature_direction, steering
from .translate import average_sources, stitch
from .unpaired import fit_unpaired

__version__ = "0.1.0"

__all__ = ["Frame", "fit_frame", "refine_joint", "generalized_procrustes", "units", "attach", "fit_unpaired",
           "Dictionary", "train_topk", "shared_features", "feature_direction", "steering", "stitch", "average_sources",
           "pair_positions", "windows", "window_means", "blocks", "capture", "encode", "load_lm", "read_gain",
           "start_token"]
