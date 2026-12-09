"""MCP-style server: JSON-RPC 2.0 over stdio, following MCP protocol shapes.

Supported methods:
  * ``initialize``   -> protocol version, capabilities, server info
  * ``ping``         -> empty result
  * ``tools/list``   -> search_documents, ask_documents, list_documents
  * ``tools/call``   -> dispatch to the RAG pipeline
Notifications (any method starting with ``notifications/``) are accepted
and produce no response, per JSON-RPC / MCP convention.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .rag import DocumentAssistant

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "mcp-enterprise-document-assistant", "version": "0.1.0"}

TOOLS = [
    {
        "name": "search_documents",
        "description": "Semantic (vector) search over the indexed enterprise documents. Returns ranked passages with scores.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "top_k": {"type": "integer", "description": "Max results to return.", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ask_documents",
        "description": "Ask a question and get an answer grounded in the indexed documents, with citations to the source passages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Question to answer from the documents."},
                "top_k": {"type": "integer", "description": "Passages to retrieve.", "default": 4},
            },
            "required": ["question"],
        },
    },
    {
        "name": "list_documents",
        "description": "List every indexed document with its title, size and chunk count.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _result(req_id, result) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(payload) -> dict:
    """Wrap a tool payload the way MCP tools/call results are shaped."""
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
        "isError": False,
        "structuredContent": payload if isinstance(payload, dict) else {"result": payload},
    }


class McpServer:
    def __init__(self, assistant: DocumentAssistant):
        self.assistant = assistant

    def call_tool(self, name: str, arguments: dict):
        args = arguments or {}
        if name == "search_documents":
            return {"results": self.assistant.search(args.get("query", ""), int(args.get("top_k", 5)))}
        if name == "ask_documents":
            return self.assistant.ask(args.get("question", ""), int(args.get("top_k", 4)))
        if name == "list_documents":
            return {"documents": self.assistant.list_documents()}
        raise ValueError(f"Unknown tool: {name}")

    def handle(self, request: dict) -> dict | None:
        method = request.get("method", "")
        req_id = request.get("id")
        if method.startswith("notifications/"):
            return None
        params = request.get("params") or {}
        try:
            if method == "initialize":
                return _result(req_id, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                })
            if method == "ping":
                return _result(req_id, {})
            if method == "tools/list":
                return _result(req_id, {"tools": TOOLS})
            if method == "tools/call":
                payload = self.call_tool(params.get("name", ""), params.get("arguments") or {})
                return _result(req_id, _tool_result(payload))
            return _error(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:  # surface tool errors as JSON-RPC errors
            return _error(req_id, -32603, str(exc))

    def serve(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                continue
            response = self.handle(request)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()


def default_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "docs"


def main() -> None:
    server = McpServer(DocumentAssistant(default_data_dir()))
    server.serve()


if __name__ == "__main__":
    main()
