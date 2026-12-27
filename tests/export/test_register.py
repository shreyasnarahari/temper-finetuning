import json

import pytest
from artifacts import BuildError
from exportkit import ROOT, config
from pydantic import ValidationError
from register import (
    AdapterNode,
    BuildNode,
    Node,
    Release,
    ancestry_problems,
    build_release,
    check_lineage,
    outdated,
)
from settings import load_all
from temper_train.data.families import TextFamily, load_specs

BASE = Node(id="base", kind="base", model="e4")
SFT = AdapterNode(id="sft", model="e4", parents=["base"], stage="sft")
GRPO = AdapterNode(id="grpo", model="e4", parents=["base", "sft"], stage="grpo")


def weights(name, kind, parents, model="e4", **values):
    values = {"precision": "bf16", "reason": "test", **values}
    return BuildNode(id=name, kind=kind, model=model, parents=parents, **values)


MERGE = weights("e4-bf16", "merge", ["base", "grpo"])
AWQ = weights("e4-awq", "build", ["e4-bf16"], precision="awq")
GOOD = [BASE, SFT, GRPO, MERGE, AWQ]


def changed(**nodes):
    return [nodes.get(node.id.replace("-", "_"), node) for node in GOOD]


def test_a_sound_ancestry_has_no_problems():
    assert ancestry_problems(GOOD) == []


@pytest.mark.parametrize(
    ("nodes", "problem"),
    [
        ([n for n in GOOD if n.id != "sft"], "names a parent that is not listed: sft"),
        (changed(sft=SFT.model_copy(update={"parents": ["grpo"]})), "is its own ancestor"),
        (changed(sft=SFT.model_copy(update={"model": "m14"})), "is a e4 but comes from sft"),
        (changed(e4_awq=weights("e4-awq", "build", ["e4-bf16", "sft"])), "only the merge may"),
        (
            changed(e4_bf16=weights("e4-bf16", "merge", ["base", "sft", "grpo"])),
            "sft is already part of the other",
        ),
        (
            [*GOOD, weights("twice", "merge", ["e4-bf16", "grpo"])],
            "merges into weights that are not the original ones",
        ),
        (changed(e4_bf16=weights("e4-bf16", "merge", [])), "exactly one original model"),
        ([*GOOD, BASE], "the same ID"),
    ],
    ids=[
        "missing",
        "circular",
        "wrong model",
        "on a build",
        "sft twice",
        "merged twice",
        "no origin",
        "repeated",
    ],
)
def test_broken_ancestries_are_named(nodes, problem):
    assert problem in "; ".join(ancestry_problems(nodes))


def test_the_committed_configs_define_the_fourteen_scored_builds():
    release = build_release("test", load_all(ROOT / "configs/export"), ROOT)
    builds = release.builds()
    scored = {name for name, build in builds.items() if build.scored}
    assert scored == {
        *("g31-fp8", "g31-awq", "g31-q8", "g31-q4"),
        *(f"{m}-{f}" for m in ("m14", "e4") for f in ("bf16", "fp8", "awq", "q8", "q4")),
    }
    assert builds.keys() - scored == {"g31-bf16"}  # only a parent, it does not fit on the card
    assert {b.status for b in builds.values()} == {"missing"}
    assert all("has not been selected" in (b.reason or "") for b in builds.values())
    assert [m.reference for m in release.models] == ["g31-fp8", "e4-bf16", "m14-bf16"]
    assert Release.model_validate_json(release.model_dump_json()) == release


def test_the_committed_release_manifest_is_current():
    path = ROOT / "docs/results/m7/release.json"
    saved = Release.model_validate_json(path.read_text("utf-8"))
    assert saved == build_release(saved.release, load_all(ROOT / "configs/export"), ROOT)


def test_a_status_needs_its_evidence():
    with pytest.raises(ValidationError, match="no checksum"):
        weights("x", "build", ["e4-bf16"], status="built")
    with pytest.raises(ValidationError, match="names no revision"):
        weights("x", "build", ["e4-bf16"], status="staged", sha256="a" * 64)
    with pytest.raises(ValidationError, match="without a reason"):
        weights("x", "build", ["e4-bf16"], reason=None)


def test_a_new_parent_marks_its_builds_as_outdated():
    merge = weights("e4-bf16", "merge", ["base", "grpo"], status="built", sha256="b" * 64)
    awq = weights("e4-awq", "build", ["e4-bf16"], parent_sha256={"e4-bf16": "a" * 64})
    assert outdated({"e4-bf16": merge, "e4-awq": awq}) == {"e4-awq": "e4-bf16"}
    fresh = awq.model_copy(update={"parent_sha256": {"e4-bf16": "b" * 64}})
    assert outdated({"e4-bf16": merge, "e4-awq": fresh}) == {}


# What the checkpoints say about themselves


def pinned():
    document = config().model_dump(mode="json")
    for number, adapter in enumerate(document["adapters"], 1):
        adapter |= {
            "step": number,
            "revision": f"{number}" * 40,
            "adapter_sha256": f"{number}" * 64,
        }
    return config(adapters=document["adapters"])


def manifests(settings):
    spec = load_specs(ROOT / "configs/train/families.yaml")[settings.model]
    base = {**settings.base.model_dump(), "storage": "bf16"}
    sft, _ = settings.adapters
    parent = {key: getattr(sft, key) for key in ("run", "step", "revision", "adapter_sha256")}
    identity = {"tokenizer": TextFamily(spec, ROOT).digests}
    return [
        {"training_identity": {**identity, "stage": "sft", "config": {"base": base}}},
        {
            "training_identity": {
                **identity,
                "stage": "grpo",
                "config": {"base": base, "parent": parent},
            }
        },
    ]


def test_the_lineage_is_read_from_the_checkpoints(monkeypatch):
    monkeypatch.chdir(ROOT)
    settings = pinned()
    check_lineage(settings, manifests(settings))


@pytest.mark.parametrize(
    ("path", "value", "problem"),
    [
        ((1, "config", "parent", "step"), 9, "continued sft-gemma4-e4b-r16, which is not"),
        ((1, "config", "parent"), None, "continued the base model"),
        ((0, "config", "base", "repository"), "google/gemma-4-31B-it", "was trained on google"),
        ((1, "tokenizer", "template"), "0" * 64, "another tokenizer or template"),
        ((1, "stage"), "dpo", "is a dpo run, not grpo"),
    ],
    ids=["other parent", "no parent", "other base", "stale tokenizer", "other stage"],
)
def test_a_checkpoint_with_another_history_is_refused(monkeypatch, path, value, problem):
    monkeypatch.chdir(ROOT)
    settings = pinned()
    found = json.loads(json.dumps(manifests(settings)))
    number, *keys, last = path
    place = found[number]["training_identity"]
    for key in keys:
        place = place[key]
    place[last] = value
    with pytest.raises(BuildError, match=problem):
        check_lineage(settings, found)


def test_a_missed_gate_must_be_explained(tmp_path):
    for name, content in (("m4/selection", {}), ("m6/decision", {"status": "missed"})):
        path = tmp_path / f"docs/results/{name}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content))
    with pytest.raises(BuildError, match="explain it in `exploratory`"):
        build_release("r", [pinned()], tmp_path)
    explained = pinned().model_copy(update={"exploratory": "The interval touches zero."})
    release = build_release("r", [explained], tmp_path)
    last = release.models[0].adapters[-1]
    assert (last.quality, last.note) == ("exploratory", "The interval touches zero.")


def test_unpinned_adapters_stop_every_build():
    with pytest.raises(BuildError, match=r"decision\.json has to select one first"):
        config().pinned()


def test_generated_loaders_select_their_build(monkeypatch):
    import shlex

    from serve import app
    from typer.testing import CliRunner

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("VLLM_API_KEY", "test")
    builds = build_release("test", load_all(ROOT / "configs/export"), ROOT).builds()
    for name, build in builds.items():
        if not build.scored:
            assert not build.loader
            continue
        command = shlex.split(build.loader)
        assert command[:2] == ["python", "packages/export/serve.py"]
        result = CliRunner().invoke(app, command[2:])
        assert result.exit_code == 2 and f"{name} is not staged" in result.output
