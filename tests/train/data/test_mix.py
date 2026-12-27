"""Selection rules on made-up rows, then a whole mixture built from real files."""

import json
from collections import Counter

import pytest

pytest.importorskip("datasketch", reason="mixtures are built in the CPU environment")

import yaml
from enginekit import evaluation
from temper_engine.config import load_campaign
from temper_engine.importers.base import ImportedTool, ImportEnvelope, Lineage
from temper_sandbox.core.hashing import stable_hash
from temper_sandbox.core.records import Message, ToolCall
from temper_train.data import mix
from temper_train.data.mix import Candidate, Rules, Shortage, choose, hardness, without_no_call
from temper_train.data.rows import MixError, conversation, load_records, read_subset
from trainkit import ROOT, episodes, write_parent, write_toy_families


def row(name, source="temper", tags=(), template=None, length=100, rate=None, calls=0):
    return Candidate(
        row_id=name,
        source=source,
        license="x",
        shard="s",
        order=stable_hash(name),
        domain="ops" if source == "temper" else None,
        template=template,
        tags=tuple(tags),
        lengths={"m": length},
        supervised={"m": 10},
        pass_rate=rate,
        calls=calls,
    )


def many(prefix, count, **fields):
    return [row(f"{prefix}-{index:03d}", **fields) for index in range(count)]


def test_scarce_behaviors_are_placed_before_the_rest():
    pool = many("plain", 50) + many("rare", 5, tags=["no_call"])
    chosen = choose(pool, Rules({"no_call": 5}, 100, {"temper": 10}, 10))
    assert len(chosen.taken) == 10
    assert chosen.tags["no_call"] == 5
    reasons = Counter(chosen.reasons.values())
    assert reasons == {"minimum:no_call": 5, "balance": 5}


def test_a_row_that_closes_two_gaps_is_preferred():
    pool = [
        *many("one", 10, tags=["parallel"]),
        *many("two", 10, tags=["three_calls"]),
        *many("both", 3, tags=["parallel", "three_calls"]),
    ]
    chosen = choose(pool, Rules({"parallel": 3, "three_calls": 3}, 100, {"temper": 3}, 3))
    assert {r.row_id[:4] for r in chosen.taken} == {"both"}


def test_the_template_cap_holds_and_a_shortage_says_what_is_missing():
    pool = many("a", 20, tags=["no_call"], template="ops/a") + many("b", 20, template="ops/b")
    rules = Rules({"no_call": 5}, 6, {"temper": 12}, 12)
    chosen = choose(pool, rules)
    assert max(chosen.templates.values()) == 6
    with pytest.raises(Shortage) as caught:
        choose(pool, Rules({"no_call": 7}, 6, {"temper": 12}, 12))
    assert caught.value.constraint == "no_call"
    assert caught.value.reserve == {"temper": 14}


def test_all_missing_supplies_are_reported_together():
    with pytest.raises(Shortage) as caught:
        choose(
            many("a", 5, tags=["no_call"]),
            Rules({"no_call": 6, "clarify": 2}, 9, {"temper": 5, "xlam": 3}, 8),
        )
    assert caught.value.gaps == [
        "6 no_call rows needed, 5 eligible",
        "2 clarify rows needed, 0 eligible",
        "3 rows from xlam needed, 0 eligible",
    ]


def test_refusals_only_fill_what_questions_leave():
    pool = many("ask", 6, source="when2call", tags=["clarify"])
    pool += many("no", 50, source="when2call", tags=["refuse"])
    chosen = choose(pool, Rules({}, 9, {"when2call": 8}, 8))
    assert chosen.tags == {"clarify": 6, "refuse": 2}


def test_selection_does_not_depend_on_input_order():
    pool = many("a", 30, tags=["parallel"]) + many("b", 30)
    rules = Rules({"parallel": 5}, 100, {"temper": 20}, 20)
    left, right = choose(pool, rules), choose(pool[::-1], rules)
    assert {r.row_id for r in left.taken} == {r.row_id for r in right.taken}


def test_hard_rows_come_first_and_unknown_is_not_hard():
    easy, hard = row("easy", rate=0.95), row("hard", rate=0.15)
    unknown, long = row("unknown", source="toucan"), row("long", rate=0.12, calls=4)
    assert sorted([easy, unknown, hard, long], key=hardness) == [long, hard, easy, unknown]


def test_replacements_match_source_and_length_and_keep_questions():
    prefix = [
        row("answer", tags=["no_call"], length=500),
        row("question", tags=["clarify"]),
        row("w", source="when2call", tags=["refuse"], length=80),
    ]
    pool = [
        *prefix,
        row("near", tags=["parallel"], length=480),
        row("far", tags=["parallel"], length=90),
        row("other", source="toucan", length=80),
        row("also-direct", tags=["no_call"], length=500),
    ]
    assert without_no_call(prefix, pool) == {"answer": "near", "w": "other"}


# A whole mixture


def imported(number, source, behavior, turns=1):
    messages = []
    for turn in range(turns):
        messages.append(Message(role="user", content=f"{source} request {number} part {turn}"))
        if behavior != "call":
            messages.append(Message(role="assistant", content=f"Which one, {number}?"))
            continue
        call = ToolCall(id=f"call_{turn}_0", name="look_up", arguments={"n": number * 10 + turn})
        messages += [
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", content="{}", tool_call_id=call.id, name=call.name),
            Message(role="assistant", content=f"Found {number}."),
        ]
    number_schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    return ImportEnvelope(
        example_id=f"{source}/{number}",
        source=source,
        license="CC-BY-4.0",
        behavior=behavior,
        checks=[],
        messages=messages,
        tools=[ImportedTool(name="look_up", description="Look up.", parameters=number_schema)],
        lineage=Lineage(
            dataset="d", config="c", revision="r", file="f", split="train", row_key=str(number),
            row_sha256="0", generators=["g"],
        ),
    )  # fmt: skip


def parent_files(target):
    good = episodes({"direct": 12, "clarify": 6, "recover": 6, "parallel": 8, "multi": 14})
    toucan = [imported(n, "toucan", "call", turns=2) for n in range(12)]
    toucan += [imported(100, "toucan", "call", turns=1)]
    questions = [imported(n, "when2call", "clarify") for n in range(8)]
    questions += [imported(n, "when2call", "refuse") for n in range(20, 24)]
    repeated = questions[0].model_copy(update={"example_id": "when2call/copy"})
    leaked = questions[1].model_copy(
        update={
            "example_id": "when2call/leaked",
            "messages": [
                Message(role="user", content="this is the secret evaluation request"),
                Message(role="assistant", content="Which?"),
            ],
        }
    )
    return write_parent(
        target,
        good,
        episodes({"recover": 4}, wrong=True),
        imported={"toucan": toucan, "when2call": [*questions, repeated, leaked]},
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("mix")
    families, places = write_toy_families(root / "families")
    parent = parent_files(root / "parent")
    limits = {"ministral-3-14b": 60_000, "gemma-4-e4b": 60_000}
    config = mix.MixConfig.model_validate(
        {
            "name": "toy",
            "parent": {"version": "rehearsal", "path": str(parent), "allow_candidate": True},
            "families": str(families),
            "evaluation": "unused",
            "seed": 3407,
            "sources": {"temper": 30, "toucan": 8, "when2call": 6},
            "minimum": {"no_call": 8, "clarify": 8, "parallel": 6, "error_recovery": 4},
            "template_cap": 6,
            "lengths": limits,
            "hard_subset": {
                "rows": 24,
                "lengths": {"gemma-4-31b": 60_000},
                "minimum": {"no_call": 6},
                "template_cap": 5,
            },
            "prefix": 20,
        }
    )
    index = evaluation("this is the secret evaluation request")
    loaded = mix.load_pool(config, ROOT, index, places, processes=1)
    built = mix.build_mixture(config, *loaded)
    mix.write(built, root / "toy")
    return root, config, built, places, index


def test_every_row_is_accounted_for(world):
    _, config, built, _, _ = world
    reasons = Counter(reason.split(":")[0] for reason in built.excluded.values())
    assert reasons == {"not_multi_turn": 1, "duplicate_of": 1, "overlaps_evaluation": 1}
    assert built.excluded["when2call/copy"].startswith("duplicate_of:when2call/0") or (
        built.excluded.get("when2call/0", "").startswith("duplicate_of:when2call/copy")
    )
    counts = Counter(r.source for r in built.rows)
    assert counts == config.sources
    tags = Counter(tag for r in built.rows for tag in r.tags)
    assert all(tags[name] >= low for name, low in config.minimum.items())


def test_subsets_nest_and_keep_the_order(world):
    root, config, built, _, _ = world
    everything, _ = read_subset(root / "toy", "all")
    hard, _ = read_subset(root / "toy", "hard")
    prefix, _ = read_subset(root / "toy", "prefix")
    ablation, _ = read_subset(root / "toy", "no-call-ablation")
    assert everything == [r.row_id for r in built.rows]
    assert len(hard) == 24 and [name for name in everything if name in set(hard)] == hard
    assert prefix == everything[: config.prefix]
    changed = {old: new for old, new in zip(prefix, ablation, strict=True) if old != new}
    assert changed == built.replacements and changed
    tags = {name: set(built.pool[name].tags) for name in ablation}
    assert not [name for name, found in tags.items() if found & {"no_call", "refuse"}]
    assert sum("clarify" in found for found in tags.values()) >= sum(
        "clarify" in built.pool[name].tags for name in prefix
    )


def test_the_written_rows_name_their_origin(world):
    root, _, built, _, _ = world
    rows = [json.loads(line) for line in (root / "toy" / "rows.jsonl").read_text().splitlines()]
    assert len({r["row_id"] for r in rows}) == len(rows)
    first = rows[0]
    assert first["parent_revision"] == built.parent_sha256
    assert set(first["tokens"]) == {digest["vocabulary"] for digest in built.digests.values()}
    assert all(r["license"] and r["source"] and r["shard"] for r in rows)
    unknown = {r["source"] for r in rows if "error_recovery" in r["unknown_tags"]}
    assert unknown == {"toucan"}, "nobody checked whether imported calls repaired an error"


def test_payloads_come_back_in_order_from_the_parent(world):
    root, config, _, _, _ = world
    ids, _ = read_subset(root / "toy", "no-call-ablation")
    records = load_records(root / "toy", config.parent.path, ids)
    assert [mix.row_id(record) for record in records] == ids
    assert all(conversation(record)[0][-1].role == "assistant" for record in records)


def test_the_same_inputs_give_the_same_files(world, tmp_path):
    root, config, _, places, index = world
    again = mix.build_mixture(config, *mix.load_pool(config, ROOT, index, places, processes=2))
    mix.write(again, tmp_path / "toy")
    for path in (root / "toy").iterdir():
        assert (tmp_path / "toy" / path.name).read_bytes() == path.read_bytes(), path.name


def test_a_mixture_is_written_once_and_checked_when_read(world, tmp_path):
    root, _, built, _, _ = world
    with pytest.raises(MixError, match="written once"):
        mix.write(built, root / "toy")
    mix.write(built, tmp_path / "toy")
    path = tmp_path / "toy" / "hard.ids"
    path.write_text(path.read_text() + "extra\n", "utf-8")
    with pytest.raises(MixError, match="differs from its manifest"):
        read_subset(tmp_path / "toy", "hard")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"path": "nowhere"}, "must be frozen first"),
        ({"version": "v9"}, "not v9"),
        ({"manifest_sha256": "0" * 64}, "has manifest"),
        ({"allow_candidate": False}, "not sealed"),
    ],
)
def test_an_unsuitable_parent_is_refused(world, change, message):
    _, config, _, places, index = world
    parent = config.parent.model_copy(update=change)
    if "path" in change:
        parent = parent.model_copy(update={"path": ROOT / "nowhere"})
    with pytest.raises(MixError, match=message):
        mix.load_pool(config.model_copy(update={"parent": parent}), ROOT, index, places, 1)


def test_the_subset_for_a_short_context_can_force_another_choice():
    """Long rows fill the parent at first, so the parent is chosen again without them."""
    config = mix.load_config(ROOT / "configs/train/sft-v1.yaml").model_copy(
        update={
            "sources": {"temper": 10},
            "minimum": {},
            "hard_subset": mix.Subset(rows=8, lengths={"m": 200}, minimum={}, template_cap=99),
            "prefix": 4,
        }
    )
    pool = many("short", 12, length=100) + many("long", 30, length=300)
    built = mix.build_mixture(config, pool, {}, "0", {})
    assert built.rebuilt
    assert all(r.lengths["m"] == 100 for r in built.rows)


def test_the_shipped_definitions():
    original = mix.load_config(ROOT / "configs/train/sft-v1.yaml")
    candidate = mix.load_config(ROOT / "configs/train/sft-v1-noxlam.yaml")
    assert original.rows == candidate.rows == 8000
    assert original.sources == {"temper": 4800, "toucan": 1600, "when2call": 800, "xlam": 800}
    assert candidate.replaces == "sft-v1" and candidate.reason
    assert original.minimum == candidate.minimum
    raw = yaml.safe_load((ROOT / "configs/train/sft-v1.yaml").read_text("utf-8"))
    with pytest.raises(ValueError, match="names what it replaces"):
        mix.MixConfig.model_validate({**raw, "replaces": "x"})


def test_load_records_refuses_a_held_out_trajectory(tmp_path):
    import asyncio

    from temper_engine.dataset import file_sha256, write_manifest
    from temper_sandbox.core.episode import run_attempt
    from temper_sandbox.core.scripted import ScriptedPolicy
    from temper_sandbox.core.splits import SplitError
    from temper_sandbox.domains import load_domain

    domain = load_domain("pr_review")
    task = domain.task(sorted(domain.templates)[0], 1_200_001, "heldout")
    held = asyncio.run(
        run_attempt(
            task,
            domain,
            ScriptedPolicy.of(domain, domain.compiled(task.template, task.seed).golden),
            source="teacher",
        )
    )
    parent = write_parent(tmp_path / "parent", [held])
    mixture = tmp_path / "mix"
    mixture.mkdir()
    row = held.trajectory.traj_id
    (mixture / "rows.jsonl").write_text(
        json.dumps({"row_id": row, "shard": "traj/train/part-00000.parquet"}) + "\n", "utf-8"
    )
    write_manifest(mixture, {"parent": {"manifest_sha256": file_sha256(parent / "manifest.json")}})
    with pytest.raises(SplitError, match="heldout"):
        load_records(mixture, parent, [row])


def test_the_campaign_generates_what_only_it_can_supply():
    """No import holds direct answers, and none shows whether an error was repaired."""
    campaign = load_campaign(ROOT / "configs/engine/v0.1.yaml")
    supply = campaign.quotas.minima(campaign.target_verified)
    for name in ("sft-v1", "sft-v1-noxlam"):
        needed = mix.load_config(ROOT / "configs/train" / f"{name}.yaml").minimum
        for tag in ("no_call", "error_recovery"):
            assert supply[tag] >= needed[tag] * 1.1, f"{name} leaves no margin for {tag}"
