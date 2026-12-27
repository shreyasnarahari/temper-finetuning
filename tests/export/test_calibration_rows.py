"""Calibration rows from a mixture that the production code built out of real episodes."""

import json

import pytest

pytest.importorskip("datasketch", reason="mixtures are built in the CPU environment")

import calibration
from artifacts import BuildError
from enginekit import evaluation
from exportkit import ROOT, config
from temper_train.data import mix
from temper_train.data.families import load_specs, open_family
from trainkit import episodes, write_parent, write_toy_families

LIMIT = 60_000  # characters are tokens here
QUOTAS = {"recovery": 3, "long": 1, "parallel": 4, "multi_step": 4, "no_call": 6, "single": 3}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibration")
    families, places = write_toy_families(root / "families")
    counts = {"direct": 8, "clarify": 6, "recover": 6, "parallel": 8, "multi": 8, "single": 8}
    write_parent(root / "data/v0.1", episodes(counts))
    settings = mix.MixConfig.model_validate(
        {
            "name": "toy",
            "parent": {
                "version": "rehearsal",
                "path": str(root / "data/v0.1"),
                "allow_candidate": True,
            },
            "families": str(families),
            "evaluation": "unused",
            "seed": 3407,
            "sources": {"temper": 44},
            "minimum": {"no_call": 6},
            "template_cap": 20,
            "lengths": {"gemma-4-e4b": LIMIT},
            "hard_subset": {
                "rows": 10,
                "lengths": {"gemma-4-31b": LIMIT},
                "minimum": {"no_call": 1},
                "template_cap": 10,
            },
            "prefix": 10,
        }
    )
    index = evaluation("this is the secret evaluation request")
    loaded = mix.load_pool(settings, ROOT, index, places, processes=1)
    mix.write(mix.build_mixture(settings, *loaded), root / "data/toy")
    name = "gemma-4-e4b"
    return root, open_family(load_specs(families)[name], places[name]), index


@pytest.fixture
def ready(world, monkeypatch):
    root, family, index = world
    monkeypatch.setattr(calibration, "_family", lambda config: family)
    monkeypatch.setattr(calibration, "QUOTAS", QUOTAS)
    monkeypatch.setattr(calibration, "LONG", 0.05)
    monkeypatch.setattr("temper_engine.overlap.load_evaluation", lambda *a: index)
    settings = {"mixture": "data/toy", "parent": "data/v0.1", "manifest": "rows.json"}
    return root, config(calibration={**settings, "tokens": LIMIT})


def test_rows_are_chosen_pinned_and_read_back(ready):
    root, settings = ready
    document = calibration.select(settings, root)
    assert document["rows"] == sum(QUOTAS.values()) == 21
    assert {kind: len(rows) for kind, rows in document["chosen"].items()} == QUOTAS
    assert document == calibration.select(settings, root)
    path = root / "rows.json"
    path.write_text(json.dumps(document))
    with pytest.raises(BuildError, match=r"pin calibration\.sha256"):
        calibration.read_rows(settings, root)
    digest = calibration.file_sha256(path)
    pinned = settings.calibration.model_copy(update={"sha256": digest})
    rows = calibration.read_rows(settings.model_copy(update={"calibration": pinned}), root)
    expected = [row["tokens"] for group in document["chosen"].values() for row in group]
    assert [len(row) for row in rows] == expected, "the lengths that the mixture recorded"
    path.write_text(json.dumps({**document, "seed": 1}))
    with pytest.raises(BuildError, match="not the pinned one"):
        calibration.read_rows(settings.model_copy(update={"calibration": pinned}), root)


def test_another_mixture_is_refused(ready):
    root, settings = ready
    document = {**calibration.select(settings, root), "mixture_sha256": "0" * 64}
    path = root / "rows.json"
    path.write_text(json.dumps(document))
    pinned = settings.calibration.model_copy(update={"sha256": calibration.file_sha256(path)})
    with pytest.raises(BuildError, match="is not the mixture"):
        calibration.read_rows(settings.model_copy(update={"calibration": pinned}), root)
