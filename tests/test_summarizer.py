import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from summarizer import split_sentences, summarize  # noqa: E402

SAMPLE = (
    "Urban gardens help city residents grow fresh food close to home. "
    "Community gardens also give neighbors a shared place to meet and learn. "
    "Fresh vegetables from a garden can lower grocery costs for families. "
    "The weather report mentioned rain on Tuesday afternoon. "
    "Many garden programs teach children where food comes from. "
    "A small garden needs sunlight, water, and regular care to produce food."
)


class SummarizeTests(unittest.TestCase):
    def test_summary_uses_only_input_sentences(self):
        result = summarize(SAMPLE, max_sentences=2)
        for sentence in split_sentences(result.summary):
            self.assertIn(sentence, SAMPLE)
        self.assertEqual(result.summary_sentences, 2)

    def test_summary_preserves_original_order(self):
        result = summarize(SAMPLE, max_sentences=3)
        positions = [SAMPLE.index(s) for s in split_sentences(result.summary)]
        self.assertEqual(positions, sorted(positions))

    def test_keywords_exclude_stopwords(self):
        result = summarize(SAMPLE, max_sentences=2)
        self.assertIn("garden", " ".join(result.keywords))
        self.assertNotIn("the", result.keywords)

    def test_stats_are_consistent(self):
        result = summarize(SAMPLE, max_sentences=2)
        self.assertLess(result.summary_words, result.original_words)
        self.assertGreater(result.compression_ratio, 0)
        self.assertLess(result.compression_ratio, 1)

    def test_single_sentence_input(self):
        result = summarize("Only one sentence here.", max_sentences=3)
        self.assertEqual(result.summary, "Only one sentence here.")
        self.assertEqual(result.summary_sentences, 1)

    def test_chinese_text_is_split_and_scored(self):
        text = (
            "人工智慧正在改變工作方式。許多團隊使用自動化工具提高效率。"
            "人工智慧也帶來新的挑戰，團隊需要學習新技能。"
            "效率提升讓團隊有更多時間創新。"
        )
        result = summarize(text, max_sentences=2)
        self.assertEqual(result.original_sentences, 4)
        self.assertEqual(result.summary_sentences, 2)
        self.assertGreater(result.original_words, result.summary_words)
        self.assertGreater(result.summary_words, 0)
        self.assertIn("團隊", result.keywords)
        for sentence in split_sentences(result.summary):
            self.assertIn(sentence, text)

    def test_japanese_punctuation_and_mixed_text(self):
        text = "東京は大きな都市です。Many people visit Tokyo every year! 東京には多くの公園があります。"
        result = summarize(text, max_sentences=2)
        self.assertEqual(result.original_sentences, 3)
        self.assertGreater(result.original_words, 0)
        self.assertTrue(result.keywords)

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            summarize("   ")

    def test_invalid_sentence_count_raises(self):
        with self.assertRaises(ValueError):
            summarize(SAMPLE, max_sentences=0)


if __name__ == "__main__":
    unittest.main()
