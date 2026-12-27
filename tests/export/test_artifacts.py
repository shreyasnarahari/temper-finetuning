import json

import pytest
from artifacts import MANIFEST, BuildError, Recipe, load, make, require_disk

RECIPE = Recipe("e4-q4", "q4_k_m", {"e4-bf16": "a" * 64}, {"group": 128}, {"llama.cpp": "b1"})


def writer(text="weights", calls=None):
    def write(target):
        if calls is not None:
            calls.append(target)
        (target / "model.gguf").write_text(text)
        return {"seconds": 1}

    return write


def test_a_finished_build_is_reused(tmp_path):
    calls = []
    first = make(RECIPE, tmp_path, writer(calls=calls))
    again = make(RECIPE, tmp_path, writer(calls=calls))
    assert len(calls) == 1
    assert first == again == load(first.directory)
    assert first.manifest["parents"] == {"e4-bf16": "a" * 64}


def test_a_converter_that_stops_halfway_leaves_nothing_ready(tmp_path):
    parent = make(Recipe("e4-bf16", "bf16", {"base": "b" * 64}), tmp_path, writer("parent"))

    def killed(target):
        (target / "model.gguf").write_text("half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        make(RECIPE, tmp_path, killed)
    assert not RECIPE.folder(tmp_path).exists()
    with pytest.raises(BuildError, match="no finished build"):
        load(RECIPE.folder(tmp_path))
    # Only the failed one is made again, from an empty directory.
    calls = []
    made = make(RECIPE, tmp_path, writer("whole", calls))
    assert list(made.manifest["files"]) == ["model.gguf"]
    assert load(parent.directory).sha256 == parent.sha256
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"tools": {"llama.cpp": "b2"}},
        {"settings": {"group": 32}},
        {"settings": {"group": 128, "calibration_sha256": "c" * 64}},
        {"parents": {"e4-bf16": "f" * 64}},
    ],
    ids=["converter", "settings", "calibration", "parent"],
)
def test_a_changed_input_makes_another_build_and_keeps_the_old_one(tmp_path, change):
    values = {"parents": RECIPE.parents, "settings": RECIPE.settings, "tools": RECIPE.tools}
    old = make(RECIPE, tmp_path, writer())
    new = make(Recipe("e4-q4", "q4_k_m", **{**values, **change}), tmp_path, writer("new"))
    assert new.directory != old.directory
    assert load(old.directory).sha256 == old.sha256


@pytest.mark.parametrize("damage", ["changed", "missing", "extra", "manifest"])
def test_a_damaged_build_is_refused_and_made_again(tmp_path, damage):
    built = make(RECIPE, tmp_path, writer())
    model = built.directory / "model.gguf"
    if damage == "changed":
        model.write_text("other!!")
    elif damage == "missing":
        model.unlink()
    elif damage == "extra":
        (built.directory / "adapter.bin").write_text("x")
    else:
        document = json.loads((built.directory / MANIFEST).read_text())
        model.write_text("forged")
        from artifacts import inventory

        document["files"] = inventory(built.directory)
        (built.directory / MANIFEST).write_text(json.dumps(document))
    with pytest.raises(BuildError):
        load(built.directory)
    assert load(make(RECIPE, tmp_path, writer()).directory).sha256 == built.sha256


def test_a_full_disk_is_noticed_before_the_build(tmp_path):
    with pytest.raises(BuildError, match="GB free"):
        require_disk(tmp_path, 10**18)
