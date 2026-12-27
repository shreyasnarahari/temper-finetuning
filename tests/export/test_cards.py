"""Cards from a made-up release: one missed target, one unavailable format, one withheld source."""

import dataclasses
import json

import pytest
import yaml
from artifacts import BuildError, Recipe, make
from cards import (
    Evidence,
    Source,
    card_problems,
    dataset_card,
    model_card,
    public_files,
    read_evidence,
    with_card,
)
from exportkit import ROOT
from pydantic import ValidationError
from register import build_release
from settings import load_all

REAL = read_evidence(ROOT / "docs/results/m7/release.json", ROOT / "configs/data/sources.yaml")
MISSED = "The held-out interval touches zero."


@pytest.fixture
def evidence() -> Evidence:
    release = build_release("temper-v0.1", load_all(ROOT / "configs/export"), ROOT)
    document = release.model_dump(mode="json")
    model = next(m for m in document["models"] if m["model"] == "gemma-4-e4b")
    for step, adapter in enumerate(model["adapters"], 1):
        adapter |= {"step": 100 * step, "status": "built", "reason": None, "quality": "accepted"}
    model["adapters"][-1] |= {"quality": "exploratory", "note": MISSED}
    for number, build in enumerate(model["builds"], 1):
        if build["id"] == "e4-awq":
            build |= {"status": "unavailable", "reason": "the loader refuses it"}
        else:
            pin = {"revision": f"{number}" * 40, "sha256": f"{number}" * 64, "bytes": 8_100_000_000}
            build |= {"status": "staged", "reason": None, "repository": "org/private", **pin}
    stages = [dict(row) for row in REAL.stages]
    for row in stages:
        if row["model"] == "gemma-4-e4b":
            row |= {"test_success_at_1": "0.78", "heldout_success_at_1": "0.612345", "missing": ""}
            row["acceptance"] = "missed" if row["stage"] == "grpo" else "met"
    exports = [dict(row) for row in REAL.exports]
    for row in exports:
        if row["artifact"] == "e4-q4":
            row |= {"difference_points": "-2.0", "low": "-6.0", "high": "2.0", "reason": ""}
            row["tolerance"] = "met" if row["split"] == "test" else "missed"
    return dataclasses.replace(
        REAL, release=type(release).model_validate(document), stages=stages, exports=exports
    )


def test_a_card_names_everything_that_went_wrong(evidence):
    text = model_card(evidence, "e4-q4", "org/temper-e4b-gguf")
    assert card_problems(text, evidence, "e4-q4") == []
    assert f"**Exploratory.** This model missed a target of its plan: {MISSED}" in text
    assert "**GRPO missed its target.**" in text
    assert "`e4-awq` is unavailable: the loader refuses it." in text
    assert "| -2.00 (-6.0 to +2.0) | -2.00 (-6.0 to +2.0) | missed |" in text
    assert "**Use: research only**" in text and "license: other" in text
    assert "| 61.2% |" in text and "| 78.0% |" in text
    assert "hf download org/temper-e4b-gguf e4-q4.gguf --revision temper-v0.1" in text


def test_the_load_example_is_valid_json(evidence):
    for artifact in ("e4-q4", "e4-fp8"):
        text = model_card(evidence, artifact, "org/x")
        body = json.loads(text.split("-d '")[1].split("'\n")[0])
        assert body["model"] == artifact
        assert body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    "artifact", sorted(b.id for b in REAL.release.builds().values() if b.scored)
)
def test_the_cards_of_the_committed_release_are_sound(artifact):
    text = model_card(REAL, artifact)
    assert card_problems(text, REAL, artifact) == []
    assert "This build has not been published." in text and "not measured" in text


def test_ministral_uses_its_own_tokenizer():
    text = model_card(REAL, "m14-fp8", "org/x")
    assert "--tokenizer-mode mistral" in text and "enable_thinking" not in text


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda t: t.replace("Toucan-1.5M (Xu et al., 2025)", ""), "no credit for Toucan"),
        (lambda t: t + "See docs/results/m6/reviews/7.json\n", "private reference"),
        (lambda t: t + "Files are in org/temper-ckpt\n", "private reference"),
        (lambda t: t + "TODO\n", "unresolved placeholder 'TODO'"),
        (lambda t: t + "Step None\n", "unresolved placeholder 'None'"),
        (lambda t: t.replace("artifact: e4-q4", "artifact: e4-q8"), "for e4-q8, not e4-q4"),
        (lambda t: t.replace("**Exploratory.**", ""), "exploratory status is missing"),
    ],
    ids=["credit", "review", "repository", "todo", "none", "other build", "status"],
)
def test_a_broken_card_is_refused(evidence, change, problem):
    text = change(model_card(evidence, "e4-q4", "org/x"))
    assert problem in "; ".join(card_problems(text, evidence, "e4-q4"))


def test_a_rerun_makes_the_card_stale(evidence):
    text = model_card(evidence, "e4-q4", "org/x")
    exports = [dict(row) for row in evidence.exports]
    next(r for r in exports if r["artifact"] == "e4-q4")["difference_points"] = "-1.0"
    rerun = dataclasses.replace(evidence, exports=exports)
    assert card_problems(text, rerun, "e4-q4") == ["the numbers changed since the card was written"]


def test_the_released_copy_holds_the_build_and_its_card(evidence, tmp_path):
    def write(target):
        (target / "e4-q4.gguf").write_bytes(b"weights")
        return {}

    build = make(Recipe("e4-q4", "q4_k_m", {"e4-bf16": "a" * 64}), tmp_path, write)
    made = with_card(build, evidence, "org/x", tmp_path)
    assert set(made.manifest["files"]) == {"README.md", "e4-q4.gguf"}
    assert made.manifest["parents"] == {"e4-q4": build.sha256}
    assert "e4-q4.gguf" in (made.directory / "README.md").read_text()


# The dataset


MANIFEST = {
    "version": "v0.1",
    "files": [
        {"path": f"{source}.parquet", "source": source, "license": license, "rows": 10, "public": p}
        for source, license, p in (
            ("teacher", "MIT", True),
            ("when2call", "CC-BY-4.0", True),
            ("toucan", "Apache-2.0", False),
            ("xlam", "CC-BY-4.0", True),
        )
    ],
}


def test_restricted_rows_are_credited_but_withheld():
    text = dataset_card(REAL, MANIFEST)
    assert "| xLAM function calling 60k | 10 | CC-BY-4.0 | Salesforce xLAM and APIGen" in text
    assert "withheld: The source is gated" in text
    assert "| Temper sandbox trajectories | 10 | MIT |" in text
    assert "No person has audited this version yet." in text
    assert public_files(MANIFEST, REAL.sources) == {
        "publish": ["teacher.parquet", "when2call.parquet"],
        "withhold": ["toucan.parquet", "xlam.parquet"],
    }


def test_rows_with_an_older_license_are_not_published():
    files = [{**MANIFEST["files"][0], "license": "unlicensed-internal"}]
    found = public_files({**MANIFEST, "files": files}, REAL.sources)
    assert found == {"publish": [], "withhold": ["teacher.parquet"]}


def test_the_campaign_writes_the_license_that_the_cards_name():
    campaign = yaml.safe_load((ROOT / "configs/engine/v0.1.yaml").read_text("utf-8"))
    assert campaign["license"] == next(s for s in REAL.sources if s.id == "temper").license


def test_an_unknown_source_stops_the_card():
    files = [{**MANIFEST["files"][0], "source": "mystery"}]
    with pytest.raises(BuildError, match="says nothing about mystery"):
        dataset_card(REAL, {**MANIFEST, "files": files})


def test_a_source_must_explain_itself():
    good = REAL.sources[1].model_dump()
    with pytest.raises(ValidationError, match="withheld without a reason"):
        Source.model_validate({**good, "redistribute": False})
    with pytest.raises(ValidationError, match="without a license"):
        Source.model_validate({**good, "license": None})


def test_sources_match_what_the_importers_record():
    from temper_engine.importers import toucan, when2call, xlam

    known = {source.id: source for source in REAL.sources}
    for name, module in (("toucan", toucan), ("when2call", when2call), ("xlam", xlam)):
        assert known[name].origin == f"{module.DATASET}@{module.REVISION}"
        assert known[name].license == module.LICENSE
