"""Request compatibility for the documented replacement of GPT-4.1 mini.

Keep this scoped to the tested model name: compatible servers and explicit model
overrides retain their own protocol. See upstream Graphiti PR #2275.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

OPENAI_DEFAULT_MODEL = "gpt-6-luna"


def luna_request(kwargs: dict[str, Any], *, responses: bool = False) -> dict[str, Any]:
    """Adapt the pinned core's request without changing its output budget or schema."""
    if kwargs.get("model") != OPENAI_DEFAULT_MODEL:
        return kwargs
    prepared = dict(kwargs)
    prepared.pop("temperature", None)
    if responses:
        prepared["reasoning"] = {"effort": "none"}
    else:
        maximum = prepared.pop("max_tokens", None)
        if maximum is not None:
            prepared["max_completion_tokens"] = maximum
        prepared["reasoning_effort"] = "none"
    prepared["extra_body"] = {
        **prepared.get("extra_body", {}),
        "prompt_cache_options": {"mode": "explicit"},
    }
    return prepared


def adapt_luna_chat(llm: Any) -> Any:
    """Cover both generic extraction and the Responses client's JSON fallback."""
    completions = llm.client.chat.completions
    create = completions.create

    @wraps(create)
    async def adapted(*args: Any, **kwargs: Any) -> Any:
        return await create(*args, **luna_request(kwargs))

    completions.create = adapted
    return llm
