import unittest

from document_assistant.embeddings import HashingEmbedder, cosine_similarity


class TestEmbeddings(unittest.TestCase):
    def setUp(self):
        self.embedder = HashingEmbedder(dimension=256)

    def test_dimension_and_determinism(self):
        a = self.embedder.embed("data retention policy")
        b = self.embedder.embed("data retention policy")
        self.assertEqual(len(a), 256)
        self.assertEqual(a, b)

    def test_identical_text_similarity_is_one(self):
        v = self.embedder.embed("refund within thirty days")
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)

    def test_related_text_scores_higher_than_unrelated(self):
        query = self.embedder.embed("how long is customer data retained")
        related = self.embedder.embed("customer data is retained for 24 months")
        unrelated = self.embedder.embed("the cafeteria menu changes every friday")
        self.assertGreater(
            cosine_similarity(query, related),
            cosine_similarity(query, unrelated),
        )

    def test_zero_vector_similarity(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
