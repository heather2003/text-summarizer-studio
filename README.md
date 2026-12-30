# Text Summarizer Studio

A small, dependency-free extractive text summarizer. Paste in an article,
notes, or a report and get a short summary, keywords, and reading stats in
seconds.

**Live demo:** [Try it on Hugging Face Spaces](https://huggingface.co/spaces/heather2003/text-summarizer-studio)

## What it does

- Picks the most representative sentences from your text and returns them in
  their original order.
- Extracts the top keywords.
- Handles English, Chinese, and Japanese text: CJK sentences are split on
  `。！？` and scored with character bigrams, since those scripts have no spaces.
- Reports word counts, compression ratio, and estimated reading time.
- Runs entirely locally: the web demo processes text in your browser, and the
  command-line tool never sends data anywhere.

## Honest positioning

This is a transparent, rule-based extractive summarizer (keyword frequency
plus sentence position). It is **not** a large language model and it never
invents text: every summary sentence comes from the input, which makes the
output easy to verify. It works best on prose with clear sentences;
poetry, tables, and heavily abbreviated notes will summarize poorly.

## Quick start

No installation and no third-party dependencies. You only need Python 3.10+.

```bash
python summarizer.py examples/sample_input.txt --sentences 3
```

Example output:

```text
Urban gardens help city residents grow fresh food close to home. Many garden programs teach children where food comes from. A small garden needs sunlight, water, and regular care to produce food.

Keywords: food, garden, gardens, fresh, urban, help, city, residents
Words: 63 -> 32 (51% of the original)
```

You can also pipe text in, or ask for JSON:

```bash
cat examples/sample_input.txt | python summarizer.py --sentences 2
python summarizer.py examples/sample_input.txt --json
```

## Use it as a library

```python
from summarizer import summarize

result = summarize(long_text, max_sentences=3)
print(result.summary)
print(result.keywords)
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

- `summarizer.py` — core algorithm and command-line interface
- `tests/test_summarizer.py` — unit tests, including edge cases
- `examples/` — sample input and its real output
- `demo/` — the static web demo published on Hugging Face Spaces

## License

MIT. See [LICENSE](LICENSE).
