# SPDX-License-Identifier: MIT
"""What the text encoders of Transformers do with inputs that they have no use for."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


def drops_token_types(model_type: str, forward: Callable[..., Any]) -> bool:
    """Tell whether this model takes ``token_type_ids`` and does not look at them.

    DistilBERT has no token types. In Transformers 5 its tokenizer is that of BERT, which returns them, and ``forward`` takes
    them as one of the options for the attention, where nothing reads them. In Transformers 4 it raises an error.
    """
    if model_type != "distilbert":
        return False
    parameters = inspect.signature(forward).parameters
    return "token_type_ids" not in parameters and any(p.kind is p.VAR_KEYWORD for p in parameters.values())
