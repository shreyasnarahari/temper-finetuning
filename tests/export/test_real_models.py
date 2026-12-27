"""The real architectures at toy size: the merge against live PEFT, and the AWQ workarounds."""

import json
from collections import UserDict

import pytest

pytest.importorskip("peft", reason="needs the parity group")

import torch
from artifacts import BuildError
from merge import capture, compare_with_peft, judge, load_weights, write_merged
from peft import LoraConfig, PeftModel, get_peft_model
from quantize import SharedStates, mappings, shared_states
from temper_train.scratch.lora import find_targets
from tinymodels import tiny
from weights import projections, read_model

NAMES = ("gemma-4-31b", "gemma-4-e4b", "ministral-3-14b")
SIZES = {
    "global_head_dim": 32,
    "layer_types": [*["sliding_attention"] * 3, "full_attention"] * 2,
}
VOCABULARY = 400


def inputs(count=4, length=20):
    generator = torch.Generator().manual_seed(5)
    return torch.randint(3, VOCABULARY - 5, (count, length), generator=generator).tolist()


@pytest.fixture(scope="module", params=NAMES)
def parts(request, tmp_path_factory):
    """A base and a trained adapter on disk, both written by the libraries themselves."""
    folder = tmp_path_factory.mktemp(request.param)
    model = tiny(request.param, VOCABULARY, **SIZES).to(torch.bfloat16)
    model.save_pretrained(folder / "base")
    (folder / "base" / "chat_template.jinja").write_text("{{ bos_token }}")
    targets = [match.path for match in find_targets(model)]
    wrapped = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in wrapped.named_parameters():
            if ".lora_B." in name:
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    wrapped.save_pretrained(folder / "adapter")
    return request.param, folder


def test_merged_files_answer_like_the_live_adapter(parts):
    name, folder = parts
    target = folder / "merged"
    target.mkdir()
    facts = write_merged(folder / "base", folder / "adapter", target)
    live = PeftModel.from_pretrained(
        load_weights(folder / "base", "cpu"), folder / "adapter"
    ).eval()
    with live.disable_adapter():
        found = {"base": capture(live, inputs(), 1, set())}
    found["model"] = capture(live, inputs(), 8, set())
    merged = load_weights(target, "cpu")
    assert not any("lora" in key for key, _ in merged.named_modules())
    verdict = judge(found, {"model": capture(merged, inputs(), 8, set())}, 0.6, tuple)
    assert verdict["status"] != "failed", verdict
    assert 0.9 < verdict["applied"] < 1.1
    # The vision and audio towers, norms and embeddings are the original bytes.
    changed = {"gemma-4-31b": 54, "gemma-4-e4b": 48, "ministral-3-14b": 56}[name]
    assert facts["compared"]["changed_tensors"] == changed
    embeddings = [m.get_input_embeddings().weight for m in (merged, live)]
    assert torch.equal(*embeddings)
    if json.loads((target / "config.json").read_text())["tie_word_embeddings"]:
        assert merged.get_output_embeddings().weight is embeddings[0]


def test_the_weights_are_exactly_what_peft_would_merge(parts):
    """Without a tolerance, so rounding noise cannot cover a doubled or missing update."""
    name, folder = parts
    base, adapter = folder / "base", folder / "adapter"
    once, twice = folder / "once", folder / "twice"
    once.mkdir(), twice.mkdir()
    write_merged(base, adapter, once)
    layers = {"gemma-4-31b": 54, "gemma-4-e4b": 48, "ministral-3-14b": 56}[name]
    assert compare_with_peft(base, adapter, once)["layers"] == layers
    write_merged(once, adapter, twice)  # no manifest here, so nothing else stops it
    for wrong in (twice, base):
        with pytest.raises(BuildError, match="not what PEFT would have merged"):
            compare_with_peft(base, adapter, wrong)


def test_a_model_without_its_adapter_is_noticed_by_its_answers(parts):
    _, folder = parts
    live = PeftModel.from_pretrained(
        load_weights(folder / "base", "cpu"), folder / "adapter"
    ).eval()
    with live.disable_adapter():
        found = {"base": capture(live, inputs(), 1, set())}
    found["model"] = capture(live, inputs(), 1, set())
    assert judge(found, {"model": found["base"]}, 0.6, tuple)["residual"] == pytest.approx(1.0)


# AWQ


def rescale(model, pairs):
    """What AWQ does before it quantizes: divide one layer's output, multiply the next weights."""
    modules = dict(model.named_modules())
    generator = torch.Generator().manual_seed(2)
    for smooth, balance in pairs:
        source = modules[smooth].weight
        scale = 0.5 + 1.5 * torch.rand(source.shape[0], generator=generator, dtype=source.dtype)
        source.copy_(source / (scale[:, None] if source.dim() == 2 else scale))
        for name in balance:
            modules[name].weight.mul_(scale)


@pytest.mark.parametrize("name", NAMES)
@torch.no_grad()
def test_our_mappings_do_not_change_what_the_model_computes(name):
    model = tiny(name, VOCABULARY, **SIZES).double().eval()
    ids = torch.tensor(inputs())
    before = model(input_ids=ids).logits
    pairs = mappings(dict(model.named_modules()), 8)
    assert len(pairs) == 24
    rescale(model, pairs)
    assert (model(input_ids=ids).logits - before).abs().max() < 1e-4


@pytest.mark.parametrize("name", NAMES[:2])
@torch.no_grad()
def test_the_mapping_that_the_library_would_use_breaks_gemma(name):
    model = tiny(name, VOCABULARY, **SIZES).double().eval()
    ids = torch.tensor(inputs())
    before = model(input_ids=ids).logits
    at = "model.language_model.layers.{}"
    llama = [
        (f"{at}.post_attention_layernorm".format(n), [f"{at}.mlp.up_proj".format(n)])
        for n in range(8)
    ]
    rescale(model, llama)
    assert (model(input_ids=ids).logits - before).abs().max() > 0.1


def test_an_unknown_layout_is_refused():
    with pytest.raises(BuildError, match="another layout"):
        mappings({"model.language_model.layers.0.input_layernorm": None}, 1)


@torch.no_grad()
def test_shared_layers_see_the_states_of_their_own_batch():
    """Stands in for the library, which gives every layer an empty store and replays attention."""
    model = tiny("gemma-4-e4b", VOCABULARY, **SIZES).float().eval()
    batches = [torch.tensor([row]) for row in inputs(3)]
    model.config.get_text_config().use_cache = False
    expected = [model(input_ids=ids).logits for ids in batches]
    layers = model.model.language_model.layers

    def empty(module, args, kwargs):
        return args, {**kwargs, "shared_kv_states": UserDict()}

    for layer in layers:
        layer.register_forward_pre_hook(empty, with_kwargs=True)
    with pytest.raises(KeyError):
        model(input_ids=batches[0])

    seen = {}

    def remember(module, args, kwargs):
        seen["call"] = (args, kwargs)

    layers[2].self_attn.register_forward_pre_hook(remember, with_kwargs=True)
    states = SharedStates(layers, len(batches))
    for _ in range(2):  # the library runs each batch twice
        for ids, logits in zip(batches, expected, strict=True):
            assert torch.equal(model(input_ids=ids).logits, logits)
            _, kwargs = seen["call"]
            layers[2].self_attn(**{**kwargs, "hidden_states": kwargs["hidden_states"].flip(1)})
    states.close()


def test_an_incomplete_calibration_is_noticed():
    model = tiny("gemma-4-e4b", VOCABULARY, **SIZES).float().eval()
    with pytest.raises(BuildError, match="once per batch"), shared_states(model, 2):
        model(input_ids=torch.tensor(inputs(1)))


@pytest.mark.parametrize("name", NAMES)
def test_projections_are_found_in_the_published_names(name, tmp_path):
    tiny(name, VOCABULARY, **SIZES).to(torch.bfloat16).save_pretrained(tmp_path)
    found = projections(read_model(tmp_path))
    assert len(found) == {"gemma-4-31b": 54, "gemma-4-e4b": 48, "ministral-3-14b": 56}[name]
    assert not any("vision" in key or "audio" in key for key in found)
