"""Pinned tokenizers and chat templates, one entry per model."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import jinja2
import jinja2.ext
import yaml
from pydantic import BaseModel, ConfigDict, Field
from temper_engine.parsers import Family
from tokenizers import Tokenizer

VOCABULARY = "tokenizer.json"
TEMPLATE = "chat_template.jinja"
# Some templates print today's date. Training data must not depend on the day it was rendered.
FIXED_DATE = datetime(2026, 1, 1, tzinfo=UTC)


class FamilyMismatchError(RuntimeError):
    """A tokenizer file is not the pinned one."""


class FamilySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    parser: Family | None
    repository: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: dict[str, str]
    bos: str | None
    eos: str
    pad: str
    terminators: tuple[str, ...] = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
    primer: str = ""
    system_markers: tuple[str, str] | None = None


def load_specs(path: Path) -> dict[str, FamilySpec]:
    rows = yaml.safe_load(path.read_text("utf-8"))
    return {name: FamilySpec(name=name, **row) for name, row in rows.items()}


class _Generation(jinja2.ext.Extension):
    """The {% generation %} block that transformers adds. It marks text and changes nothing."""

    tags = frozenset({"generation"})

    def parse(self, parser: Any) -> Any:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _compile(source: str) -> jinja2.Template:
    """The same settings as transformers, except that the date is fixed.

    transformers also runs templates in a sandbox. These are checked against a pinned digest first,
    and the sandbox makes rendering twice as slow.
    """
    environment = jinja2.Environment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, jinja2.ext.loopcontrols]
    )

    def refuse(message: str) -> None:
        raise jinja2.TemplateError(message)

    def tojson(value: Any, ensure_ascii: bool = False, indent: Any = None, **options: Any) -> str:
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, **options)

    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = refuse
    environment.globals["strftime_now"] = FIXED_DATE.strftime
    return environment.from_string(source)


@dataclass(frozen=True)
class TextFamily:
    """One model's template and tokenizer, loaded and checked."""

    spec: FamilySpec
    directory: Path

    @cached_property
    def template(self) -> jinja2.Template:
        return _compile((self.directory / TEMPLATE).read_text("utf-8"))

    @cached_property
    def tokenizer(self) -> Tokenizer:
        loaded = Tokenizer.from_file(str(self.directory / VOCABULARY))
        loaded.no_padding()
        loaded.no_truncation()
        return loaded

    def token_id(self, token: str) -> int:
        found = self.tokenizer.token_to_id(token)
        if found is None:
            raise FamilyMismatchError(f"{self.spec.name} has no token {token}")
        return found

    @cached_property
    def digests(self) -> dict[str, str]:
        """One for the template and special tokens, one for the vocabulary."""
        settings = {k: v for k, v in self.spec.files.items() if k != VOCABULARY}
        rules = self.spec.model_dump(mode="json", include={"terminators", "options", "primer"})
        text = json.dumps([settings, rules], sort_keys=True)
        return {
            "template": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "vocabulary": self.spec.files[VOCABULARY],
        }


def _verify(directory: Path, files: Mapping[str, str]) -> None:
    for name, expected in files.items():
        with open(directory / name, "rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise FamilyMismatchError(f"{directory / name} has digest {actual}, not {expected}")


def open_family(spec: FamilySpec, directory: Path | None = None) -> TextFamily:
    """Use a local directory, or fetch the pinned revision into the Hub cache."""
    if directory is None:
        from huggingface_hub import hf_hub_download

        paths = [
            Path(hf_hub_download(spec.repository, name, revision=spec.revision))
            for name in spec.files
        ]
        directory = paths[0].parent
    _verify(directory, spec.files)
    return TextFamily(spec, directory)
