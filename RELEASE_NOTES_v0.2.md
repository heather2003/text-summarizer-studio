# Text Summarizer Studio v0.2

## What's new

- Chinese and Japanese support: sentences are split on CJK punctuation and scored with character bigrams, so Chinese/Japanese text now gets a real summary, keywords, and character-based stats instead of being returned as one sentence.
- English behavior is unchanged: the sample still goes from 63 words to a 32-word summary.
- The Hugging Face demo and the Python CLI share the same logic and results.

## Verification

- 9 unit tests pass, including new Chinese, Japanese punctuation, and mixed-language cases.
- Chinese sample check: 91 characters/units condensed to 36, with keywords extracted.

## Honest positioning

Still a transparent, rule-based extractive summarizer — not a large language model. Every summary sentence comes from the input text.
