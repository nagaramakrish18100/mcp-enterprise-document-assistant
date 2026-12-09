# MCP Enterprise Document Assistant

A portfolio implementation of an MCP-enabled enterprise document assistant of the kind built professionally: a [Model Context Protocol](https://modelcontextprotocol.io) style server that lets an AI client search and question a corpus of internal policy documents through retrieval-augmented generation (RAG), with citations back to the source passages.

> **What this is — and is not.** This is a clean-room portfolio project written to demonstrate the architecture and engineering patterns (MCP tool server, chunking, embeddings, vector search, cited RAG answers). It is **not** an employer's production system, it contains no real company data — the documents in `data/docs/` are fictional sample policies — and no performance or usage metrics are claimed for it.

The whole project runs on the **Python standard library alone**. No `pip install`, no API key, no network access is needed to run the server, the demo, or the tests.

## Tools exposed over MCP

| Tool | Description |
| --- | --- |
| `list_documents` | List every indexed document with title, size and chunk count. |
| `search_documents` | Vector search over the indexed documents; returns ranked passages with cosine-similarity scores. |
| `ask_documents` | Answer a question from the retrieved passages (extractive RAG) and return the answer **with citations** to the chunks it came from. |

## Architecture

```
                JSON-RPC 2.0 over stdio (MCP protocol shapes)
  MCP client  ───────────────────────────────────────────────►  McpServer
  (demo_client.py,                                            initialize /
   Claude Desktop,                                            tools/list /
   any MCP host)                                              tools/call
                                                                      │
                                                                      ▼
                                                              DocumentAssistant
                                                              (RAG pipeline)
        ┌──────────────────┬──────────────────┬──────────────────────┤
        ▼                  ▼                  ▼                      ▼
   documents.py       chunking.py       embeddings.py          vector_store.py
   load .md/.txt      paragraph-aware   HashingEmbedder        VectorStore interface
   from data/docs/    overlapping       (default, offline)     ├─ InMemoryVectorStore
                      chunks            OpenAI-compatible      └─ PgVectorStore (stub,
                                        embedder (optional,        optional)
                                        via OPENAI_API_KEY)
```

Indexing happens once at startup: documents → chunks → embeddings → vector store. A query is embedded with the same embedder, the top-k chunks are retrieved by cosine similarity, and `ask_documents` composes an extractive answer from the retrieved sentences, returning chunk-level citations.

### Design choices worth noting

- **Deterministic local embedder.** The default embedder is a hashed bag-of-words model (unigrams + bigrams, 256 dimensions, signed hashing, L2-normalised). It is not a neural model — the trade-off is deliberate: zero downloads, fully reproducible scores, and tests that never flake. Set `OPENAI_API_KEY` (optionally `OPENAI_EMBEDDING_MODEL` / `OPENAI_BASE_URL`) and the factory in `embeddings.py` swaps in an OpenAI-compatible HTTP embedder implemented with `urllib`, still with no required dependencies.
- **pgvector-ready storage.** Retrieval code depends only on the `VectorStore` protocol. `InMemoryVectorStore` does exact brute-force cosine search (fine at this scale); `PgVectorStore` is a clearly-marked optional stub documenting the table shape and the `<=>` cosine-distance query a production deployment would use.
- **Extractive answers, honestly labelled.** Without an LLM, `ask_documents` answers by selecting the retrieved sentences that share terms with the question. With an LLM in the loop, the same retrieved chunks and citation objects are exactly what you would hand the model as grounded context.

## Tech stack

- Python 3.10+ (standard library only: `json`, `hashlib`, `urllib`, `subprocess`, `unittest`, …)
- MCP-style JSON-RPC 2.0 over stdio — `initialize`, `tools/list`, `tools/call`, notifications
- RAG: paragraph-aware chunking with overlap, hashed embeddings, cosine similarity
- Tests: `unittest` (also discoverable by `pytest`)

## How to run

```bash
# 1. Demo — starts the server as a subprocess, does the MCP handshake,
#    lists tools, searches and asks a question:
python3 demo_client.py

# 2. Server on its own (newline-delimited JSON-RPC on stdin/stdout):
python3 server.py
{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_documents", "arguments": {"query": "refund window", "top_k": 3}}}

# 3. Tests:
python3 -m unittest discover -s tests -v
```

To index your own documents, replace the files under `data/docs/` (`.md` / `.txt`) — the server re-indexes on startup.

## Example output

From `python3 demo_client.py` (abridged):

```
== initialize ==
Server: mcp-enterprise-document-assistant v0.1.0 (protocol 2024-11-05)

== tools/list ==
- search_documents: Semantic (vector) search over the indexed enterprise documents. Returns ranked passages with scores.
- ask_documents: Ask a question and get an answer grounded in the indexed documents, with citations to the source passages.
- list_documents: List every indexed document with its title, size and chunk count.

== search_documents: 'how long do we keep customer data' ==
[0.224] Data Retention Policy (data-retention-policy#0): # Data Retention Policy  This fictional policy describes ...

== ask_documents ==
Q: How long is customer data retained and when is it deleted?
A: Customer data is retained for the duration of the customer relationship and for 24 months after the account is closed. After the 24 month retention period ends, customer data is permanently deleted from production systems within 30 days. Customers may request early deletion of their data at any time. Verified deletion requests are completed within 30 days, and a deletion confirmation is sent to the account owner when the process finishes.
Citations:
- Data Retention Policy (data-retention-policy#0, score 0.4146)
- Data Retention Policy (data-retention-policy#2, score 0.2761)
```

## Project structure

```
mcp-enterprise-document-assistant/
├── README.md
├── requirements.txt          # no required deps; optional ones commented
├── server.py                 # entry point: MCP server over stdio
├── demo_client.py            # subprocess demo client (run this first)
├── document_assistant/
│   ├── __init__.py
│   ├── mcp_server.py         # JSON-RPC / MCP protocol handling + tool dispatch
│   ├── rag.py                # DocumentAssistant: index, search, cited ask
│   ├── chunking.py           # paragraph-aware overlapping chunker
│   ├── embeddings.py         # hashing embedder + optional OpenAI-compatible one
│   ├── vector_store.py       # VectorStore protocol, in-memory impl, pgvector stub
│   └── documents.py          # .md/.txt document loading
├── data/docs/                # fictional sample policies (refund, retention,
│                             # access control, incident response)
└── tests/
    ├── test_chunking.py
    ├── test_embeddings.py
    └── test_server.py        # initialize / tools/list / tools/call end-to-end
```

## Possible extensions

- Implement `PgVectorStore` against PostgreSQL + pgvector for persistent, larger-scale indexing.
- Feed the retrieved chunks to an LLM for abstractive answers, keeping the same citation objects.
- Add MCP `resources`/`prompts` primitives and document-ingestion tools.
