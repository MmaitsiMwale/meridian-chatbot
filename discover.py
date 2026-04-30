"""
discover.py — connect to the MCP server and dump tool definitions.


Usage:
    python discover.py

Outputs:
    - Pretty-prints each tool to stdout
    - Writes tools_discovered.json for reference
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from dotenv import load_dotenv

from mcp_client import MCPClient


async def main() -> int:
    load_dotenv()
    url = os.getenv("MCP_SERVER_URL")
    if not url:
        print("ERROR: MCP_SERVER_URL not set in .env", file=sys.stderr)
        return 1

    client = MCPClient(url)
    await client.connect()
    try:
        tools = await client.list_tools()
    finally:
        await client.aclose()

    print(f"\nDiscovered {len(tools)} tools at {url}\n")
    print("=" * 70)
    for i, t in enumerate(tools, 1):
        fn = t["function"]
        print(f"\n[{i}] {fn['name']}")
        print(f"    {fn['description']}")
        params = fn.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required", []))
        if props:
            print("    Parameters:")
            for pname, pschema in props.items():
                marker = "*" if pname in required else " "
                ptype = pschema.get("type", "any")
                pdesc = pschema.get("description", "")
                print(f"      {marker} {pname} ({ptype}): {pdesc}")
        else:
            print("    Parameters: none")
    print("\n" + "=" * 70)

    out_path = "tools_discovered.json"
    with open(out_path, "w") as f:
        json.dump(tools, f, indent=2)
    print(f"\nFull schema written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
