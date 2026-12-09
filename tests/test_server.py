import unittest
from pathlib import Path

from document_assistant.mcp_server import McpServer
from document_assistant.rag import DocumentAssistant

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


class TestMcpServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = McpServer(DocumentAssistant(DATA_DIR))

    def _call(self, name, arguments=None):
        resp = self.server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        })
        self.assertNotIn("error", resp)
        return resp["result"]["structuredContent"]

    def test_initialize(self):
        resp = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(resp["result"]["serverInfo"]["name"], "mcp-enterprise-document-assistant")
        self.assertIn("protocolVersion", resp["result"])

    def test_tools_list(self):
        resp = self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in resp["result"]["tools"]}
        self.assertEqual(names, {"search_documents", "ask_documents", "list_documents"})

    def test_list_documents(self):
        payload = self._call("list_documents")
        titles = {d["title"] for d in payload["documents"]}
        self.assertIn("Data Retention Policy", titles)
        self.assertGreaterEqual(len(payload["documents"]), 3)

    def test_search_documents_finds_retention(self):
        payload = self._call("search_documents", {"query": "how long is customer data retained", "top_k": 3})
        self.assertTrue(payload["results"])
        self.assertEqual(payload["results"][0]["doc_id"], "data-retention-policy")

    def test_ask_documents_returns_citations(self):
        payload = self._call("ask_documents", {"question": "When are refunds issued?"})
        self.assertTrue(payload["answer"])
        self.assertTrue(payload["citations"])

    def test_unknown_tool_errors(self):
        resp = self.server.handle({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        })
        self.assertIn("error", resp)

    def test_notification_has_no_response(self):
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))


if __name__ == "__main__":
    unittest.main()
