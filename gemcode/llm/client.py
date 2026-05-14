"""
thin async wrapper around ollama's chat and embeddings http api.

we don't use the official ollama python sdk because it abstracts away streaming
in a way that makes it harder to control the output loop. doing it raw with httpx
gives us direct access to the server-sent event stream.
"""

import json
from typing import AsyncIterator

import httpx

from gemcode.config import Config


class OllamaClient:
    def __init__(self, config: Config):
        self.config = config
        # base_url means we can call client.post("/api/chat") without repeating the host
        self._client = httpx.AsyncClient(
            base_url=config.ollama_url,
            timeout=120.0,  # generation can be slow on underpowered hardware
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def is_available(self) -> bool:
        """ping ollama to verify it's running before we try anything else."""
        try:
            resp = await self._client.get("/api/tags")
            return resp.status_code == 200
        except httpx.ConnectError:
            return False

    async def model_exists(self, model: str) -> bool:
        """check whether a specific model tag is available locally in ollama."""
        resp = await self._client.get("/api/tags")
        resp.raise_for_status()
        tags = resp.json().get("models", [])
        return any(m["name"] == model or m["name"].startswith(model) for m in tags)

    async def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        """
        call /api/chat with stream=true and yield each parsed json object as it arrives.

        ollama streams ndjson: one json object per line, with a "done" field set to true
        on the final message. tool call info appears in the last non-streaming message,
        so we accumulate and yield the full response at the end when tools are involved.
        """
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        async with self._client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield obj

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """
        non-streaming chat call — waits for the full response.
        used when we need the complete output before deciding what to do next
        (e.g. when parsing tool calls, where we need the full json to be present).
        """
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        resp = await self._client.post("/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()
