from typing import Annotated, Literal

from pydantic import Field

from ...core.tool import NoArgs, ToolArgs

__all__ = [
    "Citation",
    "CorpusQuery",
    "DocRef",
    "DocSection",
    "FactQuery",
    "NewNote",
    "NoArgs",
    "NoteRef",
    "SubjectRef",
]

Year = Annotated[int, Field(ge=1900, le=2100)]


class CorpusQuery(ToolArgs):
    query: str = Field(min_length=1, description="Words that must all appear in the title.")
    year: Year | None = None


class DocRef(ToolArgs):
    doc_id: str = Field(min_length=1, description="Document ID, for example DOC-2071.")


class DocSection(DocRef):
    section: str = Field(min_length=1, description="Section name from list_sections.")


class FactQuery(ToolArgs):
    subject: str = Field(min_length=1)
    topic: Literal["storage", "inflow", "depth"]
    year: Year


class SubjectRef(ToolArgs):
    subject: str = Field(min_length=1)


class NewNote(ToolArgs):
    title: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=4000)


class NoteRef(ToolArgs):
    note_id: str = Field(min_length=1)


class Citation(DocSection):
    claim: str = Field(min_length=1, max_length=1000, description="The statement being supported.")
