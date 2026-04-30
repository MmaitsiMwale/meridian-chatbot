"""
app.py — Meridian Electronics support chatbot.

Architecture:

    Gradio ChatInterface
           |
           v
    handle_message()  <-- sync wrapper, runs one full turn
           |
           +-- LLMClient.chat()    [OpenRouter -> Haiku, falls back to Nemotron]
           |
           +-- MCPClient.call_tool() [via streamable HTTP to backend]
           |
           v
    Updated message history -> Gradio renders the assistant reply

Tool-calling loop:
  We let the LLM call as many tools as it needs in sequence (e.g. authenticate
  -> then look up order). We cap iterations to prevent runaway loops.
"""

from __future__ import annotations

import json
import logging
import os

import gradio as gr
from dotenv import load_dotenv

from llm_client import LLMClient
from mcp_client import MCPClient, run_async
from system_prompt import SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("meridian.app")

load_dotenv()

MAX_TOOL_ITERATIONS = 6  # Safety net against runaway tool loops.


# ---------------------------------------------------------------------------
# Initialise singletons. We connect to MCP once at startup and reuse.
# ---------------------------------------------------------------------------

llm = LLMClient()

mcp = MCPClient(os.environ["MCP_SERVER_URL"])
run_async(mcp.connect())
TOOLS = run_async(mcp.list_tools())
logger.info("Loaded %d tools from MCP server", len(TOOLS))


# ---------------------------------------------------------------------------
# One conversational turn.
# ---------------------------------------------------------------------------

def handle_message(user_message: str, history: list[dict]) -> str:
    """
    history is Gradio's openai-style message list (role/content dicts).
    We prepend the system prompt, append the new user message, then run the
    tool loop until the model returns a final text response.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Gradio gives us prior turns as {"role": ..., "content": ...} dicts.
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    for iteration in range(MAX_TOOL_ITERATIONS):
        msg = llm.chat(messages=messages, tools=TOOLS)

        # Append the assistant's message (text and/or tool calls) to history.
        # We build a dict the OpenAI API accepts on subsequent calls.
        assistant_entry: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        # No tool calls -> we have our final answer.
        if not msg.tool_calls:
            return msg.content or "(no response)"

        # Execute each tool call and append the results.
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                tool_args = {}
                logger.warning("Bad JSON args from model for %s", tool_name)

            logger.info("Tool call: %s(%s)", tool_name, tool_args)
            try:
                result = run_async(mcp.call_tool(tool_name, tool_args))
            except Exception as e:  # noqa: BLE001 -- surface to LLM, don't crash chat
                logger.exception("Tool %s raised", tool_name)
                result = json.dumps({"error": True, "message": str(e)})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return (
        "I'm having trouble completing that request right now. "
        "Let me hand you off to a human agent."
    )


# ---------------------------------------------------------------------------
# Gradio UI.
# ---------------------------------------------------------------------------

with gr.Blocks(title="Meridian Electronics Support") as demo:
    gr.Markdown(
        "# Meridian Electronics Support\n"
        "Hi, I'm Merid. I can help you check stock, place an order, or look up "
        "your order history. How can I help?"
    )
    chat = gr.ChatInterface(
        fn=handle_message,
        examples=[
            "What monitors do you have available?",
            "Can you tell me more about SKU MON-0054?",
            "I'd like to check my recent orders.",
            "I want to place an order — can you help?",
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))