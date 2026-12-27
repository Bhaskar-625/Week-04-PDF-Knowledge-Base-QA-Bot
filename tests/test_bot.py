import unittest
from rag_bot import split_words

class ChunkingTests(unittest.TestCase):
    def test_100_words_40_size_10_overlap_offsets(self):
        words = [f"w{i}" for i in range(100)]
        chunks = split_words(" ".join(words), 40, 10)
        self.assertEqual([c["start_offset"] for c in chunks], [0, 30, 60])
        self.assertEqual([len(c["text"].split()) for c in chunks], [40, 40, 40])

    def test_invalid_chunk_configuration(self):
        with self.assertRaises(ValueError):
            split_words("one two three", 10, 10)

    def test_empty_text(self):
        self.assertEqual(split_words("", 40, 10), [])

if __name__ == "__main__":
    unittest.main()
