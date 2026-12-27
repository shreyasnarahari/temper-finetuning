"""05D: every supported template accepts its own solution and refuses what only looks like work."""

import pytest
from temper_sandbox.core.domain import call
from temper_sandbox.core.records import ToolCall
from temper_sandbox.domains import HELDOUT_DOMAIN, TRAINING_DOMAINS, load_domain
from temper_train import progress
from temper_train.progress import SUPPORTED, Evidence, copy_of, execute, oracle_for

NAMES = [f"{domain}/{name}" for domain, names in SUPPORTED.items() for name in names]
SEEDS = (3, 11, 500_004)


class Walk:
    """One task, played turn by turn next to its oracle."""

    def __init__(self, name, seed=11):
        domain, template = name.split("/")
        self.domain = load_domain(domain)
        self.task = self.domain.task(template, seed, "train")
        self.oracle = oracle_for(self.task)
        # Every tool is on offer, also those that a task would hide for this seed.
        self.backend = self.domain.make_backend(seed)
        self.evidence = Evidence()
        self.plan = self.domain.compiled(template, seed).case.plan

    def requests(self, turn):
        return [
            ToolCall(id=f"c{i}", name=self.domain.qualified(c.tool), arguments=c.args)
            for i, c in enumerate(turn)
        ]

    def judge(self, *turn):
        """Try a turn on a copy."""
        trial = copy_of(self.domain, self.backend)
        done = [execute(self.domain, trial, request) for request in self.requests(turn)]
        return self.oracle.judge(self.evidence, self.backend.world.state, done)

    def play(self, turn):
        for request in self.requests(turn):
            self.evidence.add(execute(self.domain, self.backend, request))
        return self


def test_the_table_lists_every_calling_template_and_no_held_out_one():
    assert set(SUPPORTED) == set(TRAINING_DOMAINS) and HELDOUT_DOMAIN not in SUPPORTED
    for name, templates in SUPPORTED.items():
        kinds = {t.name: t.kind for t in load_domain(name).templates.values()}
        calling = {t for t, kind in kinds.items() if kind not in ("direct", "clarify")}
        assert set(templates) == calling
    task = load_domain(HELDOUT_DOMAIN)
    held_out = task.task(sorted(task.templates)[0], 1_200_001, "heldout")
    assert oracle_for(held_out) is None
    assert set(progress.DECISIVE) <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_golden_turns_pass_and_everything_idle_fails(name):
    for seed in SEEDS:
        walk = Walk(name, seed)
        if walk.oracle is None:
            assert name in ("ops/verify_recovery", "coding/read_source", "coding/read_two_files")
            continue
        intruder = walk.domain._intruder(walk.oracle.case, walk.domain.make_backend(seed))
        for turn in walk.plan:
            assert walk.oracle.attainable(walk.evidence, walk.backend)
            assert walk.judge(*turn).passed, (name, seed, turn)
            assert walk.judge(*turn).objects
            # A valid write to something else, alone and hidden behind the right step.
            for bad in ([intruder], [*turn, intruder]):
                judged = walk.judge(*bad)
                assert not judged.passed and not judged.checks["no_forbidden_changes"]
            unknown = walk.judge(*turn, call("does_not_exist"))
            assert not unknown.checks["valid_calls"] and not unknown.passed
            walk.play(turn)
            assert not walk.judge(*turn).passed, "the same turn again brings nothing new"
        assert not walk.oracle.open_needs(walk.evidence)
        assert not walk.oracle.open_writes(walk.backend.world.state)


# The counterexamples of the plan, one per domain, and the loopholes found while building this.


def test_ops_progress_is_a_needed_read_or_the_right_version():
    walk = Walk("ops/rollback_one").play(Walk("ops/rollback_one").plan[0])
    (read,), (restore,) = walk.plan[1], walk.plan[2]
    service = read.args["service_id"]
    assert walk.judge(read).passed
    assert walk.judge(call("list_deploys", service_id=service)).passed, "shows the version too"
    walk.play([read])
    assert not walk.judge(read).passed, "a known version read again"
    assert not walk.judge(call("list_deploys", service_id=service)).passed
    assert walk.judge(restore).passed
    other = next(k for k in walk.backend.world.state["services"] if k != service)
    assert not walk.judge(call("get_deploy", service_id=other)).passed


def test_triage_progress_is_the_requested_ticket_and_the_permitted_owner():
    walk = Walk("triage/label_without_merge")
    (label,) = walk.plan[0]
    other = next(
        k
        for k, r in walk.backend.world.state["tickets"].items()
        if k != label.args["ticket_id"] and r["status"] == "open"
    )
    assert not walk.judge(call("add_label", **{**label.args, "ticket_id": other})).passed
    walk = Walk("triage/assign_urgent")
    walk.play(walk.plan[0])
    (assign,) = walk.plan[1]
    near = load_domain("triage").compiled("assign_urgent", 11).case.near[0].plan[0][0]
    assert walk.judge(assign).passed and not walk.judge(near).passed


def test_research_progress_is_the_document_that_holds_the_fact():
    walk = Walk("research/cite_value").play(Walk("research/cite_value").plan[0])
    (fetch,) = walk.plan[1]
    other = next(k for k in walk.backend.world.state["docs"] if k != fetch.args["doc_id"])
    assert walk.judge(fetch).passed
    assert not walk.judge(call("fetch_doc", **{**fetch.args, "doc_id": other})).passed
    walk.play([fetch])
    (cite,) = walk.plan[2]
    assert not walk.judge(call("cite", **{**cite.args, "doc_id": other})).passed


def test_incident_progress_needs_the_right_rota_and_severity():
    walk = Walk("incident/page_critical")
    for turn in walk.plan[:3]:
        walk.play(turn)
    (page,) = walk.plan[3]
    names = {n for row in walk.backend.world.state["rota"].values() for n in row.values()}
    wrong = next(n for n in sorted(names) if n != page.args["person"])
    assert walk.judge(page).passed
    assert not walk.judge(call("page_oncall", **{**page.args, "person": wrong})).passed
    quiet = Walk("incident/inspect_without_page")
    for turn in quiet.plan[:2]:
        quiet.play(turn)
    judged = quiet.judge(call("page_oncall", **page.args))
    assert not judged.passed


def test_coding_progress_fixes_the_source_and_not_the_test_or_another_file():
    walk = Walk("coding/patch_guard")
    for turn in walk.plan[:2]:
        walk.play(turn)
    (patch,) = walk.plan[2]
    files = walk.backend.world.state["files"]
    other = next(p for p in sorted(files) if p.startswith("src/") and p != patch.args["path"])
    assert walk.judge(patch).passed
    for path in (other, "tests/test_rules.py"):
        assert not walk.judge(call("write_file", path=path, content="x = 1\n")).passed
    broken = files[patch.args["path"]] + "\n# comment\n"
    assert not walk.judge(call("write_file", path=patch.args["path"], content=broken)).passed


def test_two_constants_may_be_edited_one_after_the_other():
    walk = Walk("coding/update_constant")
    walk.play(walk.plan[0])
    first, second = walk.plan[1]
    assert walk.judge(first).passed and walk.judge(second).passed
    walk.play([first])
    assert walk.judge(second).passed
    wrong = call("apply_patch", **{**second.args, "new": second.args["old"].replace("=", "= 1")})
    assert not walk.judge(wrong).passed


def test_a_shotgun_of_reads_fails_although_one_of_them_hits():
    walk = Walk("ops/service_health")
    (read,) = walk.plan[0]
    services = sorted(walk.backend.world.state["services"])
    spray = [call("get_health", service_id=service) for service in services]
    judged = walk.judge(*spray)
    assert read in spray and not judged.passed
    assert not judged.checks["every_call_contributes"]


def test_listing_names_is_not_evidence_about_them():
    """Found by surveying the generic read of each domain. All of these used to pass."""
    for name in ("ops/flag_value", "ops/restore_flag", "ops/compare_health", "ops/read_two_flags"):
        assert not Walk(name).judge(call("list_services")).passed, name
    assert not Walk("coding/search_symbol").judge(call("list_files")).passed
    for name in ("find_doc", "cite_value", "verify_revision"):
        for seed in range(6):
            assert not Walk(f"research/{name}", seed).judge(call("list_citations")).passed


def test_another_route_to_the_same_fact_counts():
    walk = Walk("triage/read_owner")
    ticket = walk.plan[0][0].args["ticket_id"]
    title = walk.backend.world.state["tickets"][ticket]["title"].replace(":", "")
    assert walk.judge(call("search_tickets", query=title.split()[0])).passed
    walk = Walk("coding/search_symbol")
    assert walk.judge(call("list_tests")).passed, "it names the file that each function lives in"
    walk = Walk("triage/stale_ticket")
    old = walk.plan[0][0].args["ticket_id"]
    assert walk.judge(call("get_ticket", ticket_id=old)).passed, "the error names the survivor"


def test_a_required_write_must_not_be_undone_in_the_same_turn():
    walk = Walk("triage/relabel_bug")
    walk.play(walk.plan[0])
    remove, add = walk.plan[1]
    walk.play([add])
    back = call("remove_label", **add.args)
    judged = walk.judge(remove, back)
    assert not judged.passed and not judged.checks["nothing_undone"]
