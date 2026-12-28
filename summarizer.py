"""Extractive text summarizer with no third-party dependencies.

This is a transparent, rule-based tool. It scores sentences by keyword
frequency and position, then returns the highest-scoring sentences in their
original order. It is not a large language model and it never invents text:
every sentence in the summary comes from the input.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "you", "your", "yours",
    "yourself", "yourselves",
}

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+[\"')\]]*|[^.!?]+$")
_WORD_RE = re.compile(r"[a-z][a-z'-]*")


@dataclass
class SummaryResult:
    summary: str
    keywords: list[str]
    original_sentences: int
    summary_sentences: int
    original_words: int
    summary_words: int
    compression_ratio: float
    estimated_reading_minutes: float


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences, keeping terminal punctuation."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [s.strip() for s in _SENTENCE_RE.findall(normalized) if s.strip()]


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def summarize(text: str, max_sentences: int = 3) -> SummaryResult:
    """Return an extractive summary of ``text``.

    Raises:
        ValueError: if the text is empty or ``max_sentences`` is below 1.
    """
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least 1")

    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("input text is empty")

    content_words = [w for w in tokenize(text) if w not in STOPWORDS]
    frequencies = Counter(content_words)
    max_frequency = max(frequencies.values(), default=1)

    scored: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        words = [w for w in tokenize(sentence) if w not in STOPWORDS]
        if words:
            score = sum(frequencies[w] / max_frequency for w in words) / len(words)
        else:
            score = 0.0
        # A small position bonus: opening sentences often frame the topic.
        score += 0.15 / (index + 1)
        # Mildly prefer informative sentences over very short fragments.
        score += min(len(words), 20) / 200
        scored.append((score, index, sentence))

    chosen_count = min(max_sentences, len(sentences))
    chosen = sorted(scored, reverse=True)[:chosen_count]
    chosen.sort(key=lambda item: item[1])  # restore original order
    summary = " ".join(sentence for _, _, sentence in chosen)

    keywords = [word for word, _ in frequencies.most_common(8)]
    original_words = len(tokenize(text))
    summary_words = len(tokenize(summary))

    return SummaryResult(
        summary=summary,
        keywords=keywords,
        original_sentences=len(sentences),
        summary_sentences=chosen_count,
        original_words=original_words,
        summary_words=summary_words,
        compression_ratio=round(summary_words / original_words, 3) if original_words else 0.0,
        estimated_reading_minutes=round(original_words / 200, 2),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize a text file extractively (no dependencies, runs locally)."
    )
    parser.add_argument("input", nargs="?", help="Input text file. Reads stdin if omitted.")
    parser.add_argument(
        "-n", "--sentences", type=int, default=3,
        help="Maximum number of summary sentences (default: 3).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    args = parser.parse_args(argv)

    text = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    try:
        result = summarize(text, max_sentences=args.sentences)
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        print(result.summary)
        print()
        print(f"Keywords: {', '.join(result.keywords)}")
        print(
            f"Words: {result.original_words} -> {result.summary_words} "
            f"({result.compression_ratio:.0%} of the original)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
