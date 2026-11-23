"""Command line parsing shared by the entry points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar, cast

from transformers import HfArgumentParser

ArgsT = TypeVar("ArgsT")


def parse_dataclass(cls: type[ArgsT], argv: Sequence[str] | None = None) -> ArgsT:
    """Parse ``argv`` (default: ``sys.argv``) into an instance of the dataclass ``cls``."""
    parser = HfArgumentParser(cast(Any, cls))
    (parsed,) = parser.parse_args_into_dataclasses(args=argv)
    return cast(ArgsT, parsed)
