"""Batches of examples that were already tokenized and masked."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from .masking import IGNORE


def collate(
    rows: Sequence[dict[str, Any]], pad: int, *, side: str = "right", multiple: int = 1
) -> dict[str, Tensor]:
    """Pad to the longest row. Padding is hidden from attention and from the loss."""
    width = max(len(row["input_ids"]) for row in rows)
    width += -width % multiple
    columns: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        ids, labels = list(row["input_ids"]), list(row["labels"])
        if len(ids) != len(labels):
            raise ValueError("input IDs and labels differ in length")
        fill = width - len(ids)
        for name, values, filler in (
            ("input_ids", ids, pad),
            ("attention_mask", [1] * len(ids), 0),
            ("labels", labels, IGNORE),
        ):
            padding = [filler] * fill
            columns[name].append(values + padding if side == "right" else padding + values)
    batch = {name: torch.tensor(values) for name, values in columns.items()}
    if "row_index" in rows[0]:
        batch["row_index"] = torch.tensor([row["row_index"] for row in rows])
    return batch
