"""
MCP client for Meridian Electronics order/support backend.

Wraps the official `mcp` Python SDK to give us a small, predictable surface:
  - connect() / aclose()  -- session lifecycle
  - list_tools()          -- one-time discovery, cached
  - call_tool(name, args) -- invoke a tool, return text content

Why a wrapper?
  The MCP SDK is async and uses context managers. Our Gradio handler will be
  sync. Centralising the asyncio bridge here keeps the rest of the app simple
  and means there is exactly one place to fix if the transport changes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)


class MCPClient:
    """Thin sync-friendly wrapper around an MCP Streamable-HTTP session."""

    def __init__(self, server_url: str):
        self.server_url = server_url
        self._session: ClientSession | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._tools_cache: list[dict[str, Any]] | None = None

    async def connect(self) -> None:
        """Open the streamable-HTTP transport and initialise the session."""
        if self._session is not None:
            return

        self._exit_stack = AsyncExitStack()
        # streamablehttp_client returns (read, write, get_session_id)
        read, write, _ = await self._exit_stack.enter_async_context(
            streamablehttp_client(self.server_url)
        )
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read, write)
        )
        await self._session.initialize()
        logger.info("MCP session initialised against %s", self.server_url)

    async def aclose(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return tool definitions in OpenAI-compatible schema, cached."""
        if self._tools_cache is not None:
            return self._tools_cache
        if self._session is None:
            raise RuntimeError("MCPClient not connected. Call connect() first.")

        response = await self._session.list_tools()
        # Translate MCP tool defs -> OpenAI/OpenRouter `tools` format.
        # OpenRouter accepts the standard OpenAI shape regardless of which
        # model (Anthropic, Nemotron, etc.) is behind the model string.
        tools: list[dict[str, Any]] = []
        for t in response.tools:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": t.inputSchema or {"type": "object", "properties": {}},
                    },
                }
            )
        self._tools_cache = tools
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool, return a string result safe to feed back to the LLM."""
        if self._session is None:
            raise RuntimeError("MCPClient not connected. Call connect() first.")

        result = await self._session.call_tool(name, arguments=arguments)

        # MCP returns a list of content blocks. For this server we expect text.
        # Concatenate text blocks; on error, surface a structured message rather
        # than raising -- the LLM can then apologise to the customer gracefully.
        if result.isError:
            return json.dumps({"error": True, "message": _flatten_content(result.content)})
        return _flatten_content(result.content)


def _flatten_content(blocks: list[Any]) -> str:
    """Pull text out of MCP content blocks. Falls back to repr for safety."""
    out: list[str] = []
    for b in blocks:
        text = getattr(b, "text", None)
        if text is not None:
            out.append(text)
        else:
            out.append(repr(b))
    return "\n".join(out) if out else ""


# ---------------------------------------------------------------------------
# Sync bridge for Gradio handlers.
# ---------------------------------------------------------------------------
# Gradio's standard handlers are sync. Rather than maintain a long-lived
# event loop per session (which gets fiddly on HF Spaces), we open a fresh
# session per request. The MCP server is stateless from our perspective
# (auth lives inside tool calls), so this is safe.

def run_async(coro):
    """Run a coroutine from sync code, creating a loop if needed."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Already inside a loop (e.g. Jupyter); use a new one in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)