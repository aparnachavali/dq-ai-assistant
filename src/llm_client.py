"""
Anthropic Claude API client wrapper.

Handles authentication and provides a simple `.complete()` interface with
structured JSON extraction.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from anthropic import Anthropic


class ClaudeClient:
    """Thin wrapper around the Anthropic SDK for structured completions."""

    def __init__(self, api_key: str | None = None, model: str = "claude-sonnet-4-5"):
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "No Anthropic API key provided. Set ANTHROPIC_API_KEY env var "
                "or pass api_key= to ClaudeClient()."
            )
        self.client = Anthropic(api_key=key)
        self.model = model

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """Send a prompt to Claude and return the raw text response."""
        messages = [{"role": "user", "content": prompt}]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "",
            messages=messages,
        )
        return response.content[0].text

    def complete_json(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """
        Send a prompt to Claude and parse the response as JSON.

        Handles Claude wrapping JSON in markdown code fences by stripping them
        before parsing. Raises ValueError if the response can't be parsed.
        """
        raw = self.complete(prompt, system=system, max_tokens=max_tokens)
        return _extract_json(raw)


def _extract_json(text: str) -> dict[str, Any]:
    """Pull JSON out of a response, tolerating markdown fences and preamble."""
    # Try direct parse first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try stripping ```json ... ``` fences.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding first { ... } block by brace matching.
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break

    raise ValueError(f"Could not extract JSON from response: {text[:200]}...")
