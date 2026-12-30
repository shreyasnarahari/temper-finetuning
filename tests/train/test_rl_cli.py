"""The M5 and M6 commands in the order of use, against a fake server and a small frozen version."""

import json
import re

import httpx
import pytest
import yaml
from policykit import NOTHING, VllmLike, imported
from support import ROOT
from temper_engine import llm
from temper_engine.dataset import write_manifest, write_shards
from temper_sandbox.domains import load_domain
from temper_train import cli
from temper_train.data import families
from temper_train.data.policy_samples import dataset_digest
from trainkit import _episode, toy_families, write_parent
from typer.testing import CliRunner

REVISION = "a" * 40
SEEDS = range(4)


class Honest(VllmLike):
    """Knows the direct answers. With an even seed it gives a wrong one."""

    def __init__(self, family):
        super().__init__(family, [], adapter=f"toy-sft@{REVISION}")
        triage = load_domain("triage")
        self.known = {}
        for seed, split in [*((s, "train") for s in SEEDS), (1_000_003, "dev")]:
            task = triage.task("draft_reply", seed, split)
            self.known[task.instruction] = triage.compiled("draft_reply", seed).golden[-1]

    def answer(self, body):
        greedy = body["temperature"] == 0
        right = greedy or body["seed"] % 2
        return self.known[body["messages"][1]["content"]] if right else "I cannot write that."


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A checkout with one frozen version, imports, two pinned configs and a server."""
    toys = toy_families(tmp_path / "families")
    write_parent(tmp_path / "data/v0.1", [_episode("triage", "draft_reply", s) for s in SEEDS])
    imports = tmp_path / "data/imports-v2"
    rows = [imported(n) for n in range(6)]
    options = {"source": "when2call", "license": "CC-BY-4.0", "folder": "when2call"}
    files = write_shards(rows, imports, "import_pairs", **options)
    write_manifest(imports, {"files": [f.model_dump(mode="json") for f in files]})
    digest = dataset_digest(tmp_path / "data/v0.1")
    parent = {"run": "toy-sft", "step": 7, "revision": REVISION, "adapter_sha256": "b" * 64}
    for name, section in (("dpo_ministral3_14b", "sampling"), ("grpo_gemma4_e4b", "prompts")):
        document = yaml.safe_load((ROOT / f"configs/train/{name}.yaml").read_text("utf-8"))
        document |= {"parent": parent, "context": 60_000}
        document[section] |= {"dataset_sha256": digest}
        if section == "sampling":
            document[section]["served_name"] = "sft"
        else:
            document["prompt_tokens"] = 50_000
        path = tmp_path / f"{section}.yaml"
        path.write_text(yaml.safe_dump(document), "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(families, "load_specs", lambda path: {n: f.spec for n, f in toys.items()})
    monkeypatch.setattr(families, "open_family", lambda spec: toys[spec.name])
    monkeypatch.setattr(cli, "_evaluation", lambda root: NOTHING)
    server = Honest(toys["ministral-3-14b"])

    def endpoint(cls, **options):
        return cls("http://host/v1", "sft", transport=httpx.MockTransport(server), **options)

    monkeypatch.setattr(llm.ChatEndpoint, "from_environment", classmethod(endpoint))
    return tmp_path, server


def invoke(*arguments, code=0):
    result = CliRunner().invoke(cli.app, [str(a) for a in arguments])
    assert result.exit_code == code, (result.output, result.exception)
    return result


def test_from_the_loading_test_to_a_pinned_pair_list(workspace):
    root, server = workspace
    run = ("--config", root / "sampling.yaml", "--store", root / "samples")
    trace = ("--trace", root / "loading.json")
    task = "triage/draft_reply/1000003"
    record = ("record-loading", "--config", root / "sampling.yaml", "--task", task)
    invoke(*record, "--output", root / "loading.json")

    # Nothing is sampled from a server that is not the recorded one.
    server.adapter = "other@" + "c" * 40
    wrong = invoke("sample", *run, *trace, "--handle", "h0", code=2)
    assert "wrong server: adapter" in wrong.output
    server.adapter = f"toy-sft@{REVISION}"

    profile = invoke("sample", *run, *trace, "--handle", "h1", "--tasks", 1)
    assert '"complete": 4' in profile.output and '"pending": 12' in profile.output
    rest = invoke("sample", *run, *trace, "--handle", "h2", "--hourly-usd", 0.77)
    assert '"complete": 16' in rest.output and '"usd_per_task"' in rest.output

    guess = invoke("pairs", *run, "--dry-run")
    assert '"pairs_per_100_tasks"' in guess.output and not (root / "data/dpo-v1").exists()
    built = invoke("pairs", *run, "--output", root / "pairs.json")
    count = int(re.search(r"pin data\.rows: (\d+)", built.output)[1])
    report = json.loads((root / "pairs.json").read_text("utf-8"))
    # One pair for every task with a right and a wrong answer, because equal answers count once.
    assert report["pairs"] == count
    assert report["sources"]["policy"] == report["samples"]["mixed_tasks"] >= 1
    assert report["sources"]["when2call"] == report["sources"]["policy"] // 2
    assert report["parents"]["policy"].endswith(f"+toy-sft/7@{REVISION}#bf16")
    again = invoke("pairs", *run, "--output", root / "pairs.json", code=2)
    assert "written once" in again.output


def test_prompts_are_cut_and_pinned(workspace):
    root, _ = workspace
    config = ("--config", root / "prompts.yaml")
    built = invoke("prompts", *config, "--output", root / "prompts.json")
    assert "pin data.ids_sha256: " in built.output
    report = json.loads((root / "prompts.json").read_text("utf-8"))
    assert report["prompts"] == 4 and report["kinds"] == {"direct": 4}


def test_an_unpinned_or_changed_dataset_is_refused(workspace):
    root, _ = workspace
    for value, message in ((None, "pin the dataset"), ("0" * 64, "the config pins")):
        document = yaml.safe_load((root / "prompts.yaml").read_text("utf-8"))
        document["prompts"]["dataset_sha256"] = value
        (root / "prompts.yaml").write_text(yaml.safe_dump(document), "utf-8")
        assert message in invoke("prompts", "--config", root / "prompts.yaml", code=2).output


def test_samples_are_never_kept_on_a_shared_mount(workspace, monkeypatch):
    from temper_engine import config

    root, _ = workspace
    monkeypatch.setattr(config, "filesystem_of", lambda path, mounts: "9p")
    run = ("--config", root / "sampling.yaml", "--store", root / "samples", "--handle", "h")
    assert "set TEMPER_SAMPLE_STORE to a local disk" in invoke("sample", *run, code=2).output


def test_pairs_refuses_another_schedule_even_for_a_preview(workspace):
    root, _ = workspace
    path = root / "sampling.yaml"
    run = ("--config", path, "--store", root / "samples")
    trace = root / "loading.json"
    invoke(
        "record-loading",
        "--config",
        path,
        "--task",
        "triage/draft_reply/1000003",
        "--output",
        trace,
    )
    invoke("sample", *run, "--trace", trace, "--handle", "h1")
    original = path.read_text()
    for section, field, value in (
        ("parent", "revision", "c" * 40),
        ("parent", "adapter_sha256", "a" * 64),
        ("sampling", "temperature", 0.22),
        ("sampling", "exclude", ["triage/draft_reply/1"]),
        ("sampling", "retries", 7),
    ):
        document = yaml.safe_load(original)
        document[section][field] = value
        path.write_text(yaml.safe_dump(document))
        for options in ([], ["--dry-run"]):
            assert "holds schedule" in invoke("pairs", *run, *options, code=2).output
    # A re-pinned dataset with identical tasks still has a different manifest identity.
    dataset = root / "data/v0.1"
    manifest = dataset / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n")
    document = yaml.safe_load(original)
    document["sampling"]["dataset_sha256"] = dataset_digest(dataset)
    path.write_text(yaml.safe_dump(document))
    assert "holds schedule" in invoke("pairs", *run, code=2).output
    assert not (root / "data/dpo-v1").exists()


def test_an_overlong_conversation_is_set_aside_while_sampling(workspace, monkeypatch):
    """Without the context length, the server's refusal ended the whole session."""
    root, _ = workspace
    found = []
    original = llm.ChatEndpoint.from_environment.__func__

    def recording(cls, **options):
        found.append(options.get("context"))
        return original(cls, **options)

    monkeypatch.setattr(llm.ChatEndpoint, "from_environment", classmethod(recording))
    config = str(root / "sampling.yaml")
    trace, task = root / "trace.json", "triage/draft_reply/1000003"
    invoke("record-loading", "--config", config, "--task", task, "--output", trace)
    invoke("sample", "--config", config, "--store", root / "s", "--trace", trace, "--handle", "h1")
    assert found[-1] == 60_000
