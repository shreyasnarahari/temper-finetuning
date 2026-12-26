from typing import Annotated

from pydantic import Field

from ...core.tool import ToolArgs


class PrRef(ToolArgs):
    pr_id: str = Field(min_length=1, description="Pull request ID, for example PR-4410.")


class PrFile(PrRef):
    path: str = Field(min_length=1)


class LineComment(PrFile):
    line: Annotated[int, Field(ge=1, le=100_000)]
    body: str = Field(min_length=1, max_length=2000)


class ChangeRequest(PrRef):
    reason: str = Field(min_length=1, max_length=2000)
