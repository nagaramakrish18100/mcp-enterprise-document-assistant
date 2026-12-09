import unittest

from document_assistant.chunking import chunk_text


class TestChunking(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n "), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("Hello world."), ["Hello world."])

    def test_long_paragraph_is_split_with_bounded_size(self):
        text = "word " * 400  # ~2000 chars, one paragraph
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 300)

    def test_paragraphs_kept_together_when_they_fit(self):
        text = "First paragraph.\n\nSecond paragraph."
        self.assertEqual(chunk_text(text, chunk_size=500), [text])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            chunk_text("x", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("x", chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()
