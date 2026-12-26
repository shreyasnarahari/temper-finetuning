from pydantic import Field

from ...core.tool import NoArgs, ToolArgs

__all__ = ["FileContent", "FileRef", "NoArgs", "OptionalFile", "Patch", "Search", "TestRef"]

PATH = r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$"


class FileRef(ToolArgs):
    path: str = Field(min_length=1, max_length=200, pattern=PATH)


class OptionalFile(ToolArgs):
    path: str | None = Field(default=None, max_length=200, pattern=PATH)


class Search(ToolArgs):
    text: str = Field(min_length=1, max_length=200, description="Exact text to look for.")


class FileContent(FileRef):
    content: str = Field(max_length=20_000, description="The complete new content.")


class Patch(FileRef):
    old: str = Field(min_length=1, max_length=5_000, description="Text that occurs exactly once.")
    new: str = Field(max_length=5_000, description="Text to put in its place.")


class TestRef(ToolArgs):
    test: str = Field(min_length=1)
