"""Unit tests for the translatent package on synthetic data. No GPU, no downloads."""
import numpy as np
import pytest
import torch

import translatent as tl

K = 8          # frame width
N_DOCS, LEN = 40, 60


def orthogonal(d, seed):
    return torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed)))[0]


def documents(latent, maps, means, scales):
    """The same documents read by several synthetic models: h_m = mean_m + scale_m * z @ map_m."""
    offsets = np.stack([np.arange(LEN), np.arange(LEN) + 1], 1)
    out = {}
    for m in maps:
        out[m] = [(means[m] + scales[m] * z @ maps[m], offsets) for z in latent]
    return out


@pytest.fixture
def world():
    g = torch.Generator().manual_seed(0)
    latent = [torch.randn(LEN, K, generator=g) for _ in range(N_DOCS)]
    maps = {"a": orthogonal(K, 1), "b": orthogonal(K, 2), "c": orthogonal(K, 3)[:, :6]}   # c is narrower
    means = {"a": torch.randn(K, generator=g), "b": torch.randn(K, generator=g), "c": torch.randn(6, generator=g)}
    scales = {"a": 1.0, "b": 3.0, "c": 0.5}
    return latent, maps, means, scales


def raw_units(models, width):
    """Gains of one with power 0 make the units the identity, so each model differs from the others by a rotation."""
    return {m: torch.ones(width[m]) for m in models}


def test_known_rotation_is_recovered(world):
    latent, maps, means, scales = world
    docs = documents(latent, {m: maps[m] for m in "ab"}, means, scales)
    frame = tl.fit_frame(docs, gains=raw_units("ab", {"a": K, "b": K}), power=0.0, device="cpu")
    h_a, h_b = docs["a"][0][0], docs["b"][0][0]
    assert torch.allclose(frame.translate("a", "b", h_a), h_b, atol=1e-4)


def test_write_inverts_read(world):
    latent, maps, means, scales = world
    docs = documents(latent, maps, means, scales)
    frame = tl.fit_frame(docs, device="cpu")
    for m in "abc":
        h = docs[m][3][0]
        assert torch.allclose(frame.write(m, frame.read(m, h)), h, atol=1e-4)


def test_round_trip_is_identity(world):
    latent, maps, means, scales = world
    docs = documents(latent, {m: maps[m] for m in "ab"}, means, scales)
    frame = tl.fit_frame(docs, device="cpu")
    h = docs["a"][5][0]
    back = frame.translate("b", "a", frame.translate("a", "b", h))
    assert torch.allclose(back, h, atol=1e-4)


def test_narrow_model_is_recovered(world):
    latent, maps, means, scales = world
    # c sees a 6-dimensional view of the latent, so translating into c loses nothing. Two things keep it from being
    # exact: c's scale comes from its own norm (smaller than the full latent's), and a projection is recovered exactly
    # only when the sample covariance is perfectly round. So check the direction, with a small margin.
    docs = documents(latent, maps, means, scales)
    frame = tl.fit_frame(docs, gains=raw_units("abc", {"a": K, "b": K, "c": 6}), power=0.0, device="cpu")
    assert frame.read_maps["c"].shape == (6, K) and frame.write_maps["c"].shape == (K, 6)
    got = frame.translate("a", "c", docs["a"][0][0]) - means["c"]
    true = docs["c"][0][0] - means["c"]
    cos = torch.nn.functional.cosine_similarity(got, true, dim=1)
    assert cos.mean() > 0.995 and cos.min() > 0.98


def fitted(world):
    """A frame fitted on the synthetic models, with their states."""
    latent, maps, means, scales = world
    docs = documents(latent, maps, means, scales)
    return tl.fit_frame(docs, device="cpu"), docs


def test_translate_direction_moves_differences(world):
    frame, docs = fitted(world)
    h = {m: docs[m][0][0] for m in ("a", "c")}
    # the difference between two states of a translates to the difference between their translations
    v = h["a"][5] - h["a"][3]
    moved = frame.translate("a", "c", h["a"][5:6]) - frame.translate("a", "c", h["a"][3:4])
    assert torch.allclose(frame.translate_direction("a", "c", v), moved[0], atol=1e-5)


def test_directions_go_through_the_frame(world):
    frame, docs = fitted(world)
    v = docs["a"][0][0][5] - docs["a"][0][0][3]
    u = frame.read_direction("a", v)
    assert u.shape == (K,)
    assert torch.allclose(frame.write_direction("c", u), frame.translate_direction("a", "c", v), atol=1e-6)
    assert torch.allclose(frame.write_direction("a", u), v, atol=1e-4)     # a's own direction comes back


def test_translate_probe_matches_translated_states(world):
    frame, docs = fitted(world)
    g = torch.Generator().manual_seed(4)
    weight, bias = torch.randn(K, 3, generator=g), torch.randn(3, generator=g)
    h_c = docs["c"][0][0]
    w_c, b_c = frame.translate_probe("a", "c", weight, bias)
    # a's probe on c's states translated into a gives the same scores as the rewritten probe on c's states
    assert torch.allclose(frame.translate("c", "a", h_c) @ weight + bias, h_c @ w_c + b_c, atol=1e-4)
    assert w_c.shape == (6, 3)


def test_model_info_reads_the_registry(tmp_path):
    frame = tl.Frame({"m": torch.zeros(2)}, {"m": torch.eye(2)}, {"m": torch.eye(2)}, {"m": 1},
                     {"models": {"m": {"hf": "org/model", "block": 1}}})
    frame.save(tmp_path / "f.pt")
    back = tl.Frame.load(tmp_path / "f.pt")
    assert back.model_info("m")["hf"] == "org/model" and back.model_info("other") == {}


def test_save_and_load(world, tmp_path):
    latent, maps, means, scales = world
    frame = tl.fit_frame(documents(latent, maps, means, scales), layers={"a": 1, "b": 2, "c": 3}, device="cpu")
    frame.save(tmp_path / "frame.pt")
    again = tl.Frame.load(tmp_path / "frame.pt")
    assert again.models == frame.models and again.layer("b") == 2
    assert torch.equal(again.read_maps["c"], frame.read_maps["c"])


def test_attach_recovers_rotation(world):
    latent, maps, means, scales = world
    docs = documents(latent, {m: maps[m] for m in "ab"}, means, scales)
    ones = raw_units("ab", {"a": K, "b": K})
    frame = tl.fit_frame(docs, gains=ones, power=0.0, device="cpu")
    new = documents(latent, {"d": orthogonal(K, 9)}, {"d": torch.zeros(K)}, {"d": 2.0})["d"]
    bigger = tl.attach(frame, "d", dict(docs, d=new), gain=torch.ones(K), power=0.0, layer=4, device="cpu")
    assert bigger.models == ["a", "b", "d"] and bigger.layer("d") == 4
    assert torch.allclose(bigger.translate("d", "b", new[0][0]), docs["b"][0][0], atol=1e-3)
    assert torch.equal(bigger.read_maps["a"], frame.read_maps["a"])   # the others are unchanged
    assert bigger.model_info("d") == {} and frame.model_info("d") == {}
    named = tl.attach(frame, "d", dict(docs, d=new), gain=torch.ones(K), power=0.0, info={"hf": "org/d"}, device="cpu")
    assert named.model_info("d") == {"hf": "org/d", "attached": True} and "models" not in frame.info


def test_refine_joint_keeps_an_aligned_frame(world):
    latent, maps, means, scales = world
    docs = documents(latent, {m: maps[m] for m in "ab"}, means, scales)
    frame = tl.fit_frame(docs, gains=raw_units("ab", {"a": K, "b": K}), power=0.0, device="cpu")
    passages = {m: frame.read(m, torch.cat([h for h, _ in docs[m][:10]])) for m in "ab"}
    joint = tl.refine_joint(frame, docs, passages, weight=0.5, device="cpu")
    h = docs["a"][0][0]
    assert torch.allclose(joint.translate("a", "b", h), docs["b"][0][0], atol=1e-3)


def test_pair_positions():
    # A splits "hello world" as "hel|lo| world" and B as "hello| wor|ld". Position 0 is a start token in both.
    a = [(0, 0), (0, 3), (3, 5), (5, 11)]
    b = [(0, 0), (0, 5), (5, 9), (9, 11)]
    ia, ib = tl.pair_positions(a, b)
    # each B token pairs with the last A token that ends at or before it: "hello" and " wor" with "lo", "ld" with " world"
    assert ia.tolist() == [2, 2, 3] and ib.tolist() == [1, 2, 3]


def test_windows():
    tokens, wins = tl.windows([0, 50, 150, 250], size=200, stride=100, count=3)
    pairs = sorted(zip(tokens.tolist(), wins.tolist()))
    assert pairs == [(0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (3, 2)]


def test_dictionary_and_shared_features():
    g = torch.Generator().manual_seed(0)
    atoms = torch.nn.functional.normalize(torch.randn(16, K, generator=g), dim=1)
    codes = torch.rand(4096, 16, generator=g) * (torch.rand(4096, 16, generator=g) < 0.15)
    x = codes @ atoms
    d = tl.train_topk(x, size=16, k=4, epochs=20, batch=128, device="cpu")
    assert torch.allclose(d.Wd.norm(dim=1), torch.ones(16), atol=1e-5)
    f = d.encode(x)
    assert ((f > 0).sum(1) <= 4).all()
    fve = 1 - ((x - d.decode(f)) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    assert fve > 0.8
    # three "models" that saw the same inputs share every feature that fires
    s = tl.shared_features({m: f for m in "abc"}, min_firings=5)
    assert torch.equal(s["shared"], s["counted"])


def test_dictionary_keeps_its_info(tmp_path):
    d = tl.Dictionary(torch.eye(K), torch.eye(K), torch.zeros(K), torch.zeros(K), k=2, info={"frame": "joint"})
    d.save(tmp_path / "d.pt")
    back = tl.Dictionary.load(tmp_path / "d.pt")
    assert back.info == {"frame": "joint"} and back.k == 2


def tiny_model():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50, n_positions=32)).eval()


def test_stitch_replaces_states():
    model = tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    new = torch.randn(2, 16)
    with tl.capture(model, 1) as plain:
        model(ids)
    with tl.stitch(model, layer=0, states=new, positions=[1, 3]), tl.capture(model, 1) as stitched:
        model(ids)
    # position 0 comes before both replaced positions, so it is unchanged. Later positions change.
    assert torch.allclose(plain["states"][0, 0], stitched["states"][0, 0])
    assert not torch.allclose(plain["states"][0, 1:], stitched["states"][0, 1:])
    # a (seq, d) and a (1, seq, d) replacement of every position give the same result
    full = torch.randn(5, 16)
    with tl.stitch(model, layer=0, states=full):
        a = model(ids).logits
    with tl.stitch(model, layer=0, states=full[None]):
        b = model(ids).logits
    assert torch.allclose(a, b)


def test_stitch_during_generation():
    model = tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    new = torch.randn(2, 16)
    with tl.stitch(model, layer=0, states=new, positions=[3, 4]):
        out = model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0)
        # the first new token must be the same as from one pass over the stitched prompt
        first = int(model(ids).logits[0, -1].argmax())
    assert out.shape == (1, 9)
    assert int(out[0, 5]) == first


def test_steering_adds_a_vector():
    model = tiny_model()
    ids = torch.tensor([[1, 2, 3]])
    v = torch.randn(16)
    with tl.capture(model, 0) as plain:
        model(ids)
    base = plain["states"].clone()
    with tl.steering(model, 0, v, strength=2.0), tl.capture(model, 1) as seen:
        model(ids)
    # the block after the steered one reads base + 2 v, so running block 1 on that input gives the same output
    expected = tl.blocks(model)[1](base + 2 * v)[0]
    assert torch.allclose(seen["states"], expected, atol=1e-5)


def test_feature_direction_goes_through_write_map(world):
    latent, maps, means, scales = world
    frame = tl.fit_frame(documents(latent, maps, means, scales), device="cpu")
    d = tl.Dictionary(torch.eye(K), torch.eye(K), torch.zeros(K), torch.zeros(K), k=2)
    v = tl.feature_direction(frame, d, 3, "c", activation=2.0)
    assert torch.allclose(v, 2.0 * frame.write_maps["c"][3])


def test_unpaired_fit_aligns_two_models():
    # each model reads its own sample of clustered states, and every cluster has a token string both models share
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(30, K, generator=g) * 3
    rot = orthogonal(K, 4)
    states, strings = {}, {}
    for m, mix in (("a", torch.eye(K)), ("b", rot)):
        label = torch.randint(30, (3000,), generator=g)
        states[m] = (centers[label] + 0.3 * torch.randn(3000, K, generator=g)) @ mix
        strings[m] = [f"tok{int(i)}" for i in label]
    frame, cost = tl.fit_unpaired(states, strings, anchors=10, iters=30, batch=500, n_fit=2500, n_heldout=500, device="cpu")
    h = centers @ torch.eye(K)
    got = frame.translate("a", "b", h) - frame.mean["b"]
    true = h @ rot - frame.mean["b"]
    assert torch.nn.functional.cosine_similarity(got, true, dim=1).mean() > 0.95


def test_widest_model_listed_second(world):
    # the reference is the widest model, here the second one listed
    latent, maps, means, scales = world
    docs = documents(latent, {m: maps[m] for m in "ca"}, means, scales)
    frame = tl.fit_frame(docs, device="cpu")
    assert frame.models == ["c", "a"] and frame.width == K
