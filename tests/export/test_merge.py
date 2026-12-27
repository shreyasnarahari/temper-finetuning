"""The merge on small files, without transformers. test_merge_models.py uses real architectures."""

import json

import exportkit
import pytest
import torch
from artifacts import BuildError
from merge import Delta, export_template, judge, match_layers, merge, read_adapter, write_merged
from safetensors.torch import load_file, save_file
from weights import read_model, stored_precision


@pytest.fixture
def parts(tmp_path):
    base = exportkit.write_base(tmp_path / "base")
    return base, exportkit.write_adapter(tmp_path / "adapter"), tmp_path / "merged"


def tensors(directory):
    return {k: v for p in sorted(directory.glob("model-*")) for k, v in load_file(p).items()}


def test_the_rank_one_fixture_of_the_scratch_module(tmp_path):
    """Input [2, 3] gives [-2, 1], from the saved file alone. A second merge would give [-6, -1]."""
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]]).to(torch.bfloat16)
    # W x = [2, 3]. The update is scale * B (A x) with A x = -1.
    delta = Delta(torch.tensor([[1.0, -1.0]]), torch.tensor([[2.0], [1.0]]), 2.0)
    merged = delta.onto(weight)
    save_file({"w": merged}, tmp_path / "w.safetensors")
    reloaded = load_file(tmp_path / "w.safetensors")["w"].float()
    x = torch.tensor([2.0, 3.0])
    assert (reloaded @ x).tolist() == [-2.0, 1.0]
    assert (delta.onto(merged).float() @ x).tolist() != [-2.0, 1.0]


def test_only_the_adapted_tensors_change(parts):
    base, adapter, target = parts
    target.mkdir()
    facts = write_merged(base, adapter, target)
    before, after = tensors(base), tensors(target)
    assert facts["layers"] == 14
    assert facts["compared"] == {"unchanged_tensors": 3, "changed_tensors": 14}
    deltas = match_layers(read_adapter(adapter), read_model(base), {"num_hidden_layers": 2})
    for name, value in before.items():
        if name in deltas:
            a, b = deltas[name].a, deltas[name].b
            exact = value.float() + 2.0 * (b @ a)
            assert torch.allclose(after[name].float(), exact, rtol=2**-7)
        else:
            assert torch.equal(after[name], value)
    # Tied embeddings stay tied: there is no output matrix in the files, and the config says so.
    assert not any("lm_head" in name for name in after)
    assert json.loads((target / "config.json").read_text())["tie_word_embeddings"]
    assert stored_precision(target) == "bf16"


def test_the_original_weights_in_mistrals_format_are_left_behind(parts):
    base, adapter, target = parts
    target.mkdir()
    write_merged(base, adapter, target)
    names = {path.name for path in target.iterdir()}
    assert "consolidated.safetensors" not in names and "params.json" not in names
    assert not any(name.startswith("adapter") for name in names)


def test_the_result_does_not_depend_on_the_machine_or_the_run(parts, tmp_path):
    base, adapter, _ = parts
    config = exportkit.config()
    one = merge(config, base, adapter, tmp_path / "one")
    two = merge(config, base, adapter, tmp_path / "two")
    assert one.sha256 == two.sha256
    assert one.manifest["parents"]["grpo/grpo-gemma4-e4b"]


def test_an_adapter_never_goes_into_a_merged_model(parts, tmp_path):
    base, adapter, _ = parts
    built = merge(exportkit.config(), base, adapter, tmp_path / "one")
    with pytest.raises(BuildError, match="is a build of ours"):
        merge(exportkit.config(), built.directory, adapter, tmp_path / "two")


def test_a_dropped_shard_stops_the_merge_before_anything_is_written(parts):
    base, adapter, target = parts
    broken = exportkit.copy(base, base.with_name("broken"))
    (broken / "model-00002-of-00002.safetensors").unlink()
    target.mkdir()
    with pytest.raises(BuildError, match="listed in the index but missing"):
        write_merged(broken, adapter, target)
    assert list(target.iterdir()) == []


def test_a_cut_off_shard_is_refused(parts):
    base, _, _ = parts
    path = base / "model-00001-of-00002.safetensors"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(BuildError, match="cut off"):
        read_model(base)


def test_adapters_that_do_not_fit_are_refused(parts, tmp_path):
    base, _, _ = parts
    found, config = read_model(base), {"num_hidden_layers": 2}
    good = read_adapter(exportkit.write_adapter(tmp_path / "good"))
    path = "model.language_model.layers.0.mlp.up_proj"
    with pytest.raises(BuildError, match="1 layers have no update"):
        match_layers({k: v for k, v in good.items() if k != path}, found, config)
    with pytest.raises(BuildError, match="for another model"):
        match_layers({**good, path.replace("s.0", "s.7"): good[path]}, found, config)
    with pytest.raises(BuildError, match="another shape"):
        wide = Delta(torch.ones(1, 9), torch.ones(4, 1), 1.0)
        match_layers({**good, path: wide}, found, config)
    tower = "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear"
    with pytest.raises(BuildError, match="for another model"):
        match_layers({**good, tower: good[path]}, found, config)


def test_layers_that_share_keys_and_values_need_no_update(parts, tmp_path):
    """E4B's files hold keys and values for layers that never use their own."""
    base, _, _ = parts
    unused = {f"model.language_model.layers.1.self_attn.{x}_proj" for x in "kv"}
    adapter = read_adapter(exportkit.write_adapter(tmp_path / "a", skip=unused))
    config = {"num_hidden_layers": 2, "num_kv_shared_layers": 1}
    assert len(match_layers(adapter, read_model(base), config)) == 12
    with pytest.raises(BuildError, match="2 layers have no update"):
        match_layers(adapter, read_model(base), {"num_hidden_layers": 2})


@pytest.mark.parametrize(
    "setting",
    [{"use_dora": True}, {"use_rslora": True}, {"alpha_pattern": {"q_proj": 4}}, {"bias": "all"}],
    ids=str,
)
def test_peft_features_that_would_be_ignored_are_refused(tmp_path, setting):
    with pytest.raises(BuildError, match="does not support"):
        read_adapter(exportkit.write_adapter(tmp_path / "a", **setting))


def test_an_untrained_adapter_is_refused(tmp_path):
    adapter = exportkit.write_adapter(tmp_path / "a")
    path = adapter / "adapter_model.safetensors"
    zero = {k: v * (".lora_A." in k) for k, v in load_file(path).items()}
    save_file(zero, path)
    with pytest.raises(BuildError, match="never trained"):
        read_adapter(adapter)


def test_a_quantized_base_is_refused(parts):
    base, adapter, target = parts
    path = base / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "quantization_config": {}}))
    target.mkdir()
    with pytest.raises(BuildError, match="full-precision"):
        write_merged(base, adapter, target)


# The verdict about the merged model


def result(logits, replies):
    return {"logits": torch.tensor([logits]), "replies": [replies]}


def verdict(merged, replies, parse=lambda ids: tuple(ids)):
    live = {"base": result([0.0, 0.0], [1]), "model": result([1.0, 0.0], [1, 2])}
    return judge(live, {"model": result(merged, replies)}, 0.6, parse)


def test_the_merge_is_judged_by_what_the_adapter_changes():
    assert verdict([1.05, 0.0], [1, 2])["status"] == "passed"
    assert verdict([0.0, 0.0], [1, 2])["status"] == "failed"  # the adapter is missing
    assert verdict([2.0, 0.0], [1, 2])["status"] == "failed"  # it was applied twice
    assert verdict([2.0, 0.0], [1, 2])["applied"] == 2.0


def test_an_adapter_without_effect_proves_nothing():
    same = result([0.0, 0.0], [1])
    with pytest.raises(BuildError, match="changes nothing"):
        judge({"base": same, "model": same}, {"model": same}, 0.6, tuple)


def test_a_changed_reply_needs_a_person():
    found = verdict([1.01, 0.0], [1, 3])
    assert (found["status"], found["changed_replies"]) == ("investigate", [0])
    same = verdict([1.01, 0.0], [1, 3], parse=lambda ids: "same call")
    assert (same["status"], same["token_mismatches"]) == ("passed", 1)


def test_the_template_loses_its_default_prompt_and_nothing_else():
    text = "{%- set default_system_message = 'Today' %}\n{#- Begin of sequence token. #}\n{{ x }}"
    patched = export_template(text)
    assert patched.replace("{%- set default_system_message = '' %}\n", "") == text
    assert patched.index("= ''") > patched.index("'Today'")
    assert export_template("{{ x }}") == "{{ x }}"
    with pytest.raises(BuildError, match="moved"):
        export_template("{%- set default_system_message = 'Today' %}")
