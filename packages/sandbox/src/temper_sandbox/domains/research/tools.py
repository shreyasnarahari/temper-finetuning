"""Ten operations on a document corpus."""

from typing import Any

from ...core.errors import ToolError
from ...core.state import World
from ...core.tool import ToolRegistry
from .backend import FIXTURES
from .schemas import (
    Citation,
    CorpusQuery,
    DocRef,
    DocSection,
    FactQuery,
    NewNote,
    NoArgs,
    NoteRef,
    SubjectRef,
)

registry = ToolRegistry("research")
_RENAMED = {old: new for new, old in FIXTURES["old_headings"].items()}


def _doc(world: World, doc_id: str) -> dict[str, Any]:
    row = world.state["docs"].get(doc_id)
    if row is not None:
        return row
    replacement = world.state["withdrawn"].get(doc_id)
    if replacement is not None:
        raise ToolError("gone", field="doc_id", replaced_by=replacement)
    raise ToolError("not_found", field="doc_id")


def _section(world: World, doc_id: str, section: str) -> dict[str, Any]:
    sections = _doc(world, doc_id)["sections"]
    if section in sections:
        return sections[section]
    if section in _RENAMED:
        raise ToolError("gone", field="section", renamed_to=_RENAMED[section])
    raise ToolError("not_found", field="section", sections=sorted(sections))


def _summary(doc_id: str, row: dict[str, Any]) -> dict[str, Any]:
    return {"doc_id": doc_id, "title": row["title"], "year": row["year"]}


@registry.tool()
def search_corpus(world: World, args: CorpusQuery) -> Any:
    """Find documents whose title contains every word of the query."""
    words = args.query.casefold().split()
    return [
        _summary(key, row)
        for key, row in sorted(world.state["docs"].items())
        if all(word in row["title"].casefold() for word in words)
        and (args.year is None or row["year"] == args.year)
    ]


@registry.tool()
def fetch_doc(world: World, args: DocSection) -> Any:
    """Read one section of a document."""
    section = _section(world, args.doc_id, args.section)
    row = _doc(world, args.doc_id)
    return {
        **_summary(args.doc_id, row),
        "publisher": row["publisher"],
        "section": args.section,
        "text": section["text"],
    }


@registry.tool()
def list_sections(world: World, args: DocRef) -> Any:
    """List the section names of a document."""
    return {"doc_id": args.doc_id, "sections": sorted(_doc(world, args.doc_id)["sections"])}


@registry.tool()
def extract_table(world: World, args: DocRef) -> Any:
    """Get a document's table of rainfall by month, in millimetres."""
    table = _doc(world, args.doc_id)["table"]
    return {"doc_id": args.doc_id, "rows": [[m, table[m]] for m in FIXTURES["months"]]}


@registry.tool()
def lookup_fact(world: World, args: FactQuery) -> Any:
    """Find which document and section cover a topic for a subject and year."""
    for key, row in sorted(world.state["docs"].items()):
        if row["subject"].casefold() == args.subject.casefold() and row["year"] == args.year:
            return {"doc_id": key, "section": args.topic}
    raise ToolError("not_found", field="subject")


@registry.tool()
def list_sources(world: World, args: SubjectRef) -> Any:
    """List every document about a subject, oldest first."""
    rows = [
        (row["year"], key, row)
        for key, row in world.state["docs"].items()
        if row["subject"].casefold() == args.subject.casefold()
    ]
    return [_summary(key, row) for _, key, row in sorted(rows, key=lambda item: item[:2])]


@registry.tool(mutates=True)
def save_note(world: World, args: NewNote) -> Any:
    """Save a new note."""
    note_id = world.next_id("NOTE")
    world.state["notes"][note_id] = {"title": args.title, "body": args.body}
    return {"note_id": note_id}


@registry.tool()
def get_note(world: World, args: NoteRef) -> Any:
    """Read a saved note."""
    row = world.state["notes"].get(args.note_id)
    if row is None:
        raise ToolError("not_found", field="note_id")
    return {"note_id": args.note_id, **row}


@registry.tool(mutates=True)
def cite(world: World, args: Citation) -> Any:
    """Record a citation that links a claim to one section of a document."""
    _section(world, args.doc_id, args.section)
    citation_id = world.next_id("CIT")
    world.state["citations"][citation_id] = {
        "doc_id": args.doc_id,
        "section": args.section,
        "claim": args.claim,
    }
    return {"citation_id": citation_id}


@registry.tool()
def list_citations(world: World, args: NoArgs) -> Any:
    """List every recorded citation."""
    return [{"citation_id": k, **row} for k, row in sorted(world.state["citations"].items())]
