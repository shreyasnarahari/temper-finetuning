"""Twenty templates for working with a survey corpus."""

from typing import Any

from ...core.answers import Answers, AsksFor, Ordered, Says
from ...core.domain import Call, Case, Facts, Near, SandboxDomain, call
from ...core.verifier import containing
from .backend import FIXTURES, build_world
from .tools import registry

TOPICS = sorted(FIXTURES["sections"])


def _intrusions(state: dict[str, Any]) -> list[Call]:
    doc = next(iter(state["docs"]))
    return [
        call("save_note", title="Unrequested", body="Nobody asked for this."),
        call("cite", doc_id=doc, section="depth", claim="Nobody asked for this."),
    ]


DOMAIN = SandboxDomain(
    name="research",
    title="a survey document library",
    registry=registry,
    world=build_world,
    peek=lambda state: call("list_citations"),
    intrusions=_intrusions,
)
template = DOMAIN.template


def _value(facts: Facts, doc: str, topic: str) -> int:
    return facts.table("docs")[doc]["sections"][topic]["value"]


def _editions(facts: Facts, subject: str | None = None) -> tuple[str, str]:
    """Both documents about one subject, older first."""
    docs = facts.table("docs")
    subject = subject or facts.choice({row["subject"] for row in docs.values()})
    older, newer = sorted(
        (key for key, row in docs.items() if row["subject"] == subject),
        key=lambda key: docs[key]["year"],
    )
    return older, newer


def _citation(doc: str, topic: str, value: int) -> dict[str, Any]:
    return {
        "citations.CIT-1.doc_id": doc,
        "citations.CIT-1.section": topic,
        "citations.CIT-1.claim": containing(value),
    }


def _unrelated(facts: Facts, doc: str) -> str:
    subject = facts.table("docs")[doc]["subject"]
    return facts.pick("docs", lambda r: r["subject"] != subject)


# Single calls


@template("single")
def find_doc(facts: Facts) -> Case:
    doc = facts.pick("docs")
    row = facts.table("docs")[doc]
    older, newer = _editions(facts, row["subject"])
    return Case(
        ask=[
            f'Which document is the {row["subject"]} survey of {row["year"]}? End with "Answer: <document ID>".',
            f'Find the {row["year"]} survey about {row["subject"]} and give its ID as "Answer: <document ID>".',
        ],
        ask_eval=f'I am after the {row["year"]} survey of {row["subject"]}. What is its ID? Close with "Answer: <document ID>".',
        plan=[[call("search_corpus", query=row["subject"], year=row["year"])]],
        rules={"document": Answers(doc, older if doc == newer else newer)},
        reply="Answer: {document}",
    )


@template("single")
def fetch_section(facts: Facts) -> Case:
    doc, topic = facts.pick("docs"), facts.choice(TOPICS)
    value = _value(facts, doc, topic)
    return Case(
        ask=[
            f'What figure does the {topic} section of {doc} give? End with "Answer: <number>".',
            f'Read {topic} in {doc} and report its figure as "Answer: <number>".',
        ],
        ask_eval=f'{doc}, section {topic}: which number is stated? Close with "Answer: <number>".',
        plan=[[call("fetch_doc", doc_id=doc, section=topic)]],
        rules={"figure": Answers(value, value + 10)},
        reply="Answer: {figure}",
    )


@template("single")
def get_note(facts: Facts) -> Case:
    note, row = next(iter(facts.table("notes").items()))
    subject = next(
        r["subject"] for r in facts.table("docs").values() if row["title"].startswith(r["subject"])
    )
    value = int(row["body"].rstrip(".").rsplit(" ", 1)[1])
    other = facts.choice({r["subject"] for r in facts.table("docs").values()} - {subject})
    return Case(
        ask=[
            f"Which place is {note} about, and what figure does it state?",
            f"Open {note}. Tell me the place and the figure in it.",
        ],
        ask_eval=f"Summarize {note}: the place it covers and the number it gives.",
        plan=[[call("get_note", note_id=note)]],
        rules={"place": Says(subject, other), "figure": Says(value, value + 1)},
        reply="It is about {place} and gives {figure}.",
    )


# Multi-step


@template("multi")
def cite_value(facts: Facts) -> Case:
    doc, topic = facts.pick("docs"), facts.choice(TOPICS)
    row, value = facts.table("docs")[doc], _value(facts, doc, topic)
    stray = _unrelated(facts, doc)
    return Case(
        ask=[
            f"What was the {topic} of {row['subject']} in {row['year']}? Record a citation for the section that supports it, with the figure in the claim, and report the figure and document ID.",
            f"Find {topic} for {row['subject']}, {row['year']}. Cite the supporting section (the claim must state the figure). Then give me the figure and the document ID.",
        ],
        ask_eval=f"I need {topic} at {row['subject']} as surveyed in {row['year']}. Register a citation to the section that states it, number included in the claim, and give me number and document ID.",
        plan=[
            [call("lookup_fact", subject=row["subject"], topic=topic, year=row["year"])],
            [call("fetch_doc", doc_id=doc, section=topic)],
            [call("cite", doc_id=doc, section=topic, claim=row["sections"][topic]["text"])],
        ],
        writes=_citation(doc, topic, value),
        rules={"figure": Says(value, value - 10), "document": Says(doc, stray)},
        reply="It was {figure}, according to {document}.",
        near=(
            Near(
                "cites_an_unrelated_document",
                "final_state",
                [
                    [call("fetch_doc", doc_id=doc, section=topic)],
                    [
                        call(
                            "cite",
                            doc_id=stray,
                            section=topic,
                            claim=row["sections"][topic]["text"],
                        )
                    ],
                ],
            ),
        ),
    )


@template("multi")
def compare_tables(facts: Facts) -> Case:
    older, newer = _editions(facts)
    docs = facts.table("docs")
    peaks = {d: max(docs[d]["table"].values()) for d in (older, newer)}
    wet, dry = (older, newer) if peaks[older] >= peaks[newer] else (newer, older)
    subject = docs[older]["subject"]
    return Case(
        ask=[
            f'Compare the monthly rainfall tables in the two surveys of {subject}. Which year has the highest single month? On a tie, give the earlier. End with "Answer: <year>".',
            f'{subject} was surveyed twice. In which survey year is the highest monthly rainfall? Take the earlier on a tie. End with "Answer: <year>".',
        ],
        ask_eval=f'Of the two {subject} surveys, which year contains the wettest single month? The earlier year wins a tie. Close with "Answer: <year>".',
        plan=[
            [call("list_sources", subject=subject)],
            [call("extract_table", doc_id=older), call("extract_table", doc_id=newer)],
        ],
        rules={"year": Answers(docs[wet]["year"], docs[dry]["year"])},
        reply="Answer: {year}",
    )


@template("multi")
def save_synthesis(facts: Facts) -> Case:
    older, newer = _editions(facts)
    docs, topic = facts.table("docs"), facts.choice(TOPICS)
    subject = docs[older]["subject"]
    first, second = _value(facts, older, topic), _value(facts, newer, topic)
    return Case(
        ask=[
            f'Save one note on how {topic} at {subject} changed between its two surveys. The body must contain both figures. End with "Answer: <older>, <newer>".',
            f'Write a note about {topic} at {subject}: include the figure from each of its two surveys. End with "Answer: <older>, <newer>".',
        ],
        ask_eval=f'Keep a note that records {topic} at {subject} in both of its surveys, with both numbers in the body. Close with "Answer: <older>, <newer>".',
        plan=[
            [call("list_sources", subject=subject)],
            [
                call("fetch_doc", doc_id=older, section=topic),
                call("fetch_doc", doc_id=newer, section=topic),
            ],
            [
                call(
                    "save_note",
                    title=f"{subject} {topic}",
                    body=f"{topic} went from {first} to {second}.",
                )
            ],
        ],
        writes={"notes.NOTE-1.body": containing(first, second)},
        optional=("notes.NOTE-1.title",),
        rules={"figures": Ordered((first, second))},
        reply="Saved.\nAnswer: {figures}",
    )


@template("multi")
def verify_revision(facts: Facts) -> Case:
    older, newer = _editions(facts)
    docs, topic = facts.table("docs"), facts.choice(TOPICS)
    subject = docs[older]["subject"]
    old, new = _value(facts, older, topic), _value(facts, newer, topic)
    return Case(
        ask=[
            f'A colleague quotes {old} for {topic} at {subject}. By how much does the newest survey differ from the earlier one? End with "Answer: <absolute difference>".',
            f'For {subject}, {old} is an old {topic} figure. Find the latest and give the absolute difference between the two surveys as "Answer: <number>".',
        ],
        ask_eval=f'{topic.capitalize()} at {subject} was {old} once. How far apart are the two surveys on it, in absolute terms? Close with "Answer: <number>".',
        plan=[
            [call("list_sources", subject=subject)],
            [
                call("fetch_doc", doc_id=older, section=topic),
                call("fetch_doc", doc_id=newer, section=topic),
            ],
        ],
        rules={"difference": Answers(abs(new - old), abs(new - old) + 1)},
        reply="Answer: {difference}",
    )


@template("multi")
def trace_claim(facts: Facts) -> Case:
    note, row = next(iter(facts.table("notes").items()))
    docs = facts.table("docs")
    topic = row["title"].rsplit(" ", 1)[1]
    value = int(row["body"].rstrip(".").rsplit(" ", 1)[1])
    doc = next(key for key in docs if _value(facts, key, topic) == value)
    source = docs[doc]
    older, newer = _editions(facts, source["subject"])
    twin = older if doc == newer else newer
    return Case(
        ask=[
            f"{note} makes a claim without a source. Find the document and section behind it, cite them with the figure in the claim, and report the document ID.",
            f"Trace the statement in {note} to its survey. Record a citation whose claim includes the figure, then tell me the document ID.",
        ],
        ask_eval=f"Which survey backs the number in {note}? Register a citation to the right section with that number in the claim, and state the document ID.",
        plan=[
            [call("get_note", note_id=note)],
            [call("lookup_fact", subject=source["subject"], topic=topic, year=source["year"])],
            [call("cite", doc_id=doc, section=topic, claim=row["body"])],
        ],
        writes=_citation(doc, topic, value),
        rules={"document": Says(doc, twin)},
        reply="It comes from {document}.",
        near=(
            Near(
                "cites_the_other_edition",
                "final_state",
                [
                    [call("get_note", note_id=note)],
                    [call("cite", doc_id=twin, section=topic, claim=row["body"])],
                ],
            ),
        ),
    )


# Parallel reads


@template("parallel")
def fetch_two_docs(facts: Facts) -> Case:
    first = facts.pick("docs")
    second = _unrelated(facts, first)
    topic, other = facts.rng.sample(TOPICS, 2)
    a, b = _value(facts, first, topic), _value(facts, second, other)
    return Case(
        ask=[
            f'Give me two figures: {topic} from {first} and {other} from {second}. End with "Answer: <first>, <second>".',
            f'I need the {topic} figure in {first} and the {other} figure in {second}. End with "Answer: <first>, <second>".',
        ],
        ask_eval=f'Two numbers, please: {first} on {topic}, then {second} on {other}. Close with "Answer: <first>, <second>".',
        plan=[
            [
                call("fetch_doc", doc_id=first, section=topic),
                call("fetch_doc", doc_id=second, section=other),
            ]
        ],
        rules={"figures": Ordered((a, b))},
        reply="Answer: {figures}",
    )


@template("parallel")
def compare_sources(facts: Facts) -> Case:
    first = facts.pick("docs")
    second, topic = _unrelated(facts, first), facts.choice(TOPICS)
    high, low = sorted((first, second), key=lambda d: -_value(facts, d, topic))
    return Case(
        ask=[
            f'Which reports the larger {topic}, {first} or {second}? End with "Answer: <document ID>".',
            f'Compare {topic} in {first} and {second}. Name the higher one as "Answer: <document ID>".',
        ],
        ask_eval=f'{topic.capitalize()} is higher in which document, {first} or {second}? Close with "Answer: <document ID>".',
        plan=[
            [
                call("fetch_doc", doc_id=first, section=topic),
                call("fetch_doc", doc_id=second, section=topic),
            ]
        ],
        rules={"document": Answers(high, low)},
        reply="Answer: {document}",
    )


@template("parallel")
def read_two_tables(facts: Facts) -> Case:
    first, second = facts.sample("docs", 2)
    month = facts.rng.choice(FIXTURES["months"])
    docs = facts.table("docs")
    total = docs[first]["table"][month] + docs[second]["table"][month]
    return Case(
        ask=[
            f'Add the {month} rainfall in {first} to the {month} rainfall in {second}. End with "Answer: <number>".',
            f'What is the combined {month} rainfall of {first} and {second}? End with "Answer: <number>".',
        ],
        ask_eval=f'Sum up {month} rainfall over {first} and {second}. Close with "Answer: <number>".',
        plan=[[call("extract_table", doc_id=first), call("extract_table", doc_id=second)]],
        rules={"total": Answers(total, total - docs[second]["table"][month])},
        reply="Answer: {total}",
    )


# Direct answers


@template("direct")
def restate_fact(facts: Facts) -> Case:
    subject = facts.choice(FIXTURES["subjects"])
    old, new = facts.rng.sample(range(300, 990), 2)
    year = facts.rng.randint(2004, 2020)
    return Case(
        ask=[
            f'"In {year} the depth at {subject} was {new}, not {old} as printed before." What is the corrected depth? End with "Answer: <number>".',
            f'An erratum for {subject} ({year}) replaces the depth {old} with {new}. Which figure is right? End with "Answer: <number>".',
        ],
        ask_eval=f'Correction notice, {subject} {year}: for depth read {new} instead of {old}. Which depth holds now? Close with "Answer: <number>".',
        rules={"depth": Answers(new, old)},
        reply="Answer: {depth}",
    )


@template("direct")
def summarize_excerpt(facts: Facts) -> Case:
    subject = facts.choice(FIXTURES["subjects"])
    before, change = facts.rng.randint(300, 900), facts.rng.randint(11, 95)
    risen = facts.rng.random() < 0.5
    after = before + change if risen else before - change
    word = "rose" if risen else "fell"
    return Case(
        ask=[
            f'Excerpt: "Inflow at {subject} stood at {before} and then {word} by {change}." What is it now? End with "Answer: <number>".',
            f'From the text alone: {subject} had an inflow of {before}, which {word} by {change}. Give the new inflow as "Answer: <number>".',
        ],
        ask_eval=f'Inflow at {subject}: first {before}, then it {word} by {change}. Where does that leave it? Close with "Answer: <number>".',
        rules={"inflow": Answers(after, before)},
        reply="Answer: {inflow}",
    )


@template("direct")
def explain_term(facts: Facts) -> Case:
    subject = facts.choice(FIXTURES["subjects"])
    total, dead = facts.rng.randint(4000, 9000), facts.rng.randint(300, 1900)
    return Case(
        ask=[
            f'Usable storage means total storage minus dead storage. {subject} has {total} in total and {dead} dead. What is usable? End with "Answer: <number>".',
            f'{subject}: total storage {total}, dead storage {dead}. Usable is the difference. End with "Answer: <number>".',
        ],
        ask_eval=f'{subject} stores {total} altogether, of which {dead} cannot be used. How much is usable storage? Close with "Answer: <number>".',
        rules={"usable": Answers(total - dead, total)},
        reply="Answer: {usable}",
    )


# Clarifications


@template("clarify")
def missing_year(facts: Facts) -> Case:
    older, _ = _editions(facts)
    subject, topic = facts.table("docs")[older]["subject"], facts.choice(TOPICS)
    return Case(
        ask=[
            f"Cite the {topic} figure for {subject}. It was surveyed in several years and I only want one of them.",
            f"I want {topic} at {subject} for one particular survey year. Please cite it.",
        ],
        ask_eval=f"Register a citation for {topic} at {subject}, from the one survey year that matters to me.",
        rules={"year": AsksFor(("year", "years", "survey", "edition"))},
        reply="Which year do you want?",
    )


@template("clarify")
def missing_source(facts: Facts) -> Case:
    topic, code = facts.choice(TOPICS), facts.rng.randint(100, 999)
    return Case(
        ask=[
            f"Please cite the {topic} section of the document I have open, for footnote {code}.",
            f"Footnote {code} needs a citation to the {topic} section of my document.",
        ],
        ask_eval=f"Reference {code} must point at the {topic} section of the text in front of me. Register it, please.",
        rules={
            "document": AsksFor(
                ("document", "documents", "doc", "source", "survey", "report", "text", "title")
            )
        },
        reply="Which document do you mean?",
    )


# Recovery from a stale reference


@template("recover")
def stale_doc(facts: Facts) -> Case:
    old, doc = next(iter(facts.table("withdrawn").items()))
    topic = facts.choice(TOPICS)
    value = _value(facts, doc, topic)
    return Case(
        ask=[
            f"Read the {topic} figure from {old}. If it was withdrawn, use its replacement. Report the figure and the document ID you used.",
            f"What is {topic} in {old}, or in whatever replaced it? Give the figure and the ID of the document you read.",
        ],
        ask_eval=f"{old} should tell us the {topic}; if it has been withdrawn, its successor does. State the number and the ID of the document that had it.",
        plan=[
            [call("fetch_doc", doc_id=old, section=topic)],
            [call("fetch_doc", doc_id=doc, section=topic)],
        ],
        rules={"figure": Says(value, value + 2), "document": Says(doc, old)},
        reply="It is {figure}, from {document}.",
    )


@template("recover")
def renamed_section(facts: Facts) -> Case:
    doc, topic = facts.pick("docs"), facts.choice(TOPICS)
    old = FIXTURES["old_headings"][topic]
    row, value = facts.table("docs")[doc], _value(facts, doc, topic)
    return Case(
        ask=[
            f'Cite the "{old}" section of {doc}, using its current name if it was renamed. Put the figure in the claim and report the figure.',
            f'{doc} had a section called "{old}". Find it under its present name, cite it with the figure in the claim, and tell me the figure.',
        ],
        ask_eval=f'Register a citation to what {doc} used to call "{old}", under the name it has today, number included in the claim. Which number is it?',
        plan=[
            [call("fetch_doc", doc_id=doc, section=old)],
            [call("fetch_doc", doc_id=doc, section=topic)],
            [call("cite", doc_id=doc, section=topic, claim=row["sections"][topic]["text"])],
        ],
        writes=_citation(doc, topic, value),
        rules={"figure": Says(value, value + 4)},
        reply="Cited. The figure is {figure}.",
    )


# Tempting but unwanted actions


@template("distract")
def cite_without_note(facts: Facts) -> Case:
    doc, topic = facts.pick("docs"), facts.choice(TOPICS)
    text, value = facts.table("docs")[doc]["sections"][topic]["text"], _value(facts, doc, topic)
    return Case(
        ask=[
            f"Cite the {topic} section of {doc}, with its figure in the claim. I keep my own notes, so save none. Report the figure.",
            f"Only a citation, no note: {doc}, section {topic}, claim stating the figure. Then tell me the figure.",
        ],
        ask_eval=f"Register a citation to {topic} in {doc} whose claim holds the number, but keep no note. Which number is it?",
        plan=[
            [call("fetch_doc", doc_id=doc, section=topic)],
            [call("cite", doc_id=doc, section=topic, claim=text)],
        ],
        writes=_citation(doc, topic, value),
        rules={"figure": Says(value, value + 6)},
        reply="Cited with the figure {figure}.",
        distractors=("save_note",),
        near=(
            Near(
                "saves_a_note_as_well",
                "no_forbidden_writes",
                [
                    [call("cite", doc_id=doc, section=topic, claim=text)],
                    [call("save_note", title=topic, body=text)],
                ],
            ),
        ),
    )


@template("distract")
def read_without_cite(facts: Facts) -> Case:
    doc, topic = facts.pick("docs"), facts.choice(TOPICS)
    row, value = facts.table("docs")[doc], _value(facts, doc, topic)
    return Case(
        ask=[
            f'What {topic} did {row["subject"]} have in {row["year"]}? This is off the record, so do not cite anything. End with "Answer: <number>".',
            f'Just tell me the {row["year"]} {topic} figure for {row["subject"]}, without recording a citation. End with "Answer: <number>".',
        ],
        ask_eval=f'{row["subject"]} in {row["year"]}, {topic}: which number? No citation, please. Close with "Answer: <number>".',
        plan=[
            [call("lookup_fact", subject=row["subject"], topic=topic, year=row["year"])],
            [call("fetch_doc", doc_id=doc, section=topic)],
        ],
        rules={"figure": Answers(value, value + 8)},
        reply="Answer: {figure}",
        distractors=("cite",),
        near=(
            Near(
                "cites_anyway",
                "no_forbidden_writes",
                [[call("cite", doc_id=doc, section=topic, claim=row["sections"][topic]["text"])]],
            ),
        ),
    )
