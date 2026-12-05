"""Steering any model in the frame along a dictionary feature."""
from contextlib import contextmanager

from .models import edit_block


def feature_direction(frame, dictionary, feature, model, activation=1.0):
    """The change in a model's state that one dictionary feature makes at the given activation.

    The feature's decoder row is a direction in the frame. The model's write map turns it into a direction in the
    model's own stream. The paper uses the feature's 95th-percentile activation over training windows.
    """
    return dictionary.Wd[feature].float() @ frame.write_maps[model] * activation


@contextmanager
def steering(model, layer, vector, strength=1.0):
    """Add strength * vector to the output of one block at every position while the context is open.

        with steering(model, frame.layer(name), direction, strength=6):
            out = model.generate(ids, max_new_tokens=128)
    """
    with edit_block(model, layer, lambda h: h + (strength * vector).to(h.device, h.dtype)):
        yield
