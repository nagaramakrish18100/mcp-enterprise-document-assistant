#!/usr/bin/env python3
"""Demo client: starts the MCP server as a subprocess and exercises it.

Run from the project root:

    python3 demo_client.py

It performs the MCP handshake (initialize), lists the tools, then calls
list_documents, search_documents and ask_documents and prints the results.
Pure standard library — no installation step.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class McpClient:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, cwd=str(ROOT),
        )
        self._id = 0

    def request(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"No response from server for {method}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"{method} failed: {resp['error']}")
        return resp["result"]

    def notify(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def call_tool(self, name: str, arguments: dict) -> dict:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return result["structuredContent"]

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def main() -> None:
    client = McpClient()
    try:
        init = client.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "demo-client", "version": "0.1.0"},
        })
        print(f"== initialize ==\nServer: {init['serverInfo']['name']} "
              f"v{init['serverInfo']['version']} (protocol {init['protocolVersion']})")
        client.notify("notifications/initialized")

        tools = client.request("tools/list")["tools"]
        print("\n== tools/list ==")
        for tool in tools:
            print(f"- {tool['name']}: {tool['description']}")

        docs = client.call_tool("list_documents", {})
        print("\n== list_documents ==")
        for doc in docs["documents"]:
            print(f"- {doc['doc_id']}: {doc['title']} ({doc['chunks']} chunks)")

        query = "how long do we keep customer data"
        hits = client.call_tool("search_documents", {"query": query, "top_k": 3})
        print(f"\n== search_documents: {query!r} ==")
        for hit in hits["results"]:
            snippet = hit["text"].replace("\n", " ")[:140]
            print(f"[{hit['score']:.3f}] {hit['title']} ({hit['chunk_id']}): {snippet}...")

        question = "How long is customer data retained and when is it deleted?"
        answer = client.call_tool("ask_documents", {"question": question, "top_k": 4})
        print(f"\n== ask_documents ==\nQ: {question}\nA: {answer['answer']}")
        print("Citations:")
        for cite in answer["citations"]:
            print(f"- {cite['title']} ({cite['chunk_id']}, score {cite['score']})")
    finally:
        client.close()
    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
