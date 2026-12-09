#!/usr/bin/env python3
"""Entry point: run the MCP document server over stdio.

Usage:
    python3 server.py        # then speak newline-delimited JSON-RPC on stdin
"""
from document_assistant.mcp_server import main

if __name__ == "__main__":
    main()
