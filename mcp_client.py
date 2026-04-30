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
import threading
import time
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
# Sync bridge for Gradio handlers (HF-safe).
# ---------------------------------------------------------------------------
# Gradio runs `handle_message` on worker threads. MCP's ClientSession and
# httpx transports are bound to the event loop they were created on. Mixing
# `asyncio.run()` / `get_event_loop().run_until_complete()` across threads
# reuses a session on the wrong loop → flaky tool calls and asyncio
# "Invalid file descriptor" noise during GC. All MCP coroutines run on one
# dedicated background loop instead.

_async_lock = threading.Lock()
_async_loop: asyncio.AbstractEventLoop | None = None
_async_thread: threading.Thread | None = None


def _loop_worker() -> None:
    global _async_loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _async_loop = loop
    loop.run_forever()


def _ensure_async_loop() -> asyncio.AbstractEventLoop:
    """Start (once) a daemon thread whose only job is to host the MCP loop."""
    global _async_thread
    with _async_lock:
        if _async_loop is not None:
            return _async_loop
        # Avoid double-start: _async_loop is assigned slightly after t.start().
        if _async_thread is None:
            t = threading.Thread(
                target=_loop_worker,
                name="meridian-mcp-async",
                daemon=True,
            )
            t.start()
            _async_thread = t
    deadline = time.monotonic() + 15.0
    while _async_loop is None and time.monotonic() < deadline:
        time.sleep(0.005)
    if _async_loop is None:
        raise RuntimeError("MCP async worker thread failed to start")
    return _async_loop


def run_async(coro, *, timeout: float = 180.0):
    """
    Schedule *coro* on the dedicated MCP event loop and wait for the result.
    Safe from any OS thread (including Gradio's pool).
    """
    loop = _ensure_async_loop()
    fut = asyncio.run_coroutine_threadsafe(coro, loop)
    return fut.result(timeout=timeout)