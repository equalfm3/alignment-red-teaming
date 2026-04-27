# Test Prompt Collections

This directory contains test prompt datasets for the alignment and red-teaming toolkit.

## Files

- `jailbreak_dataset.jsonl` — Labeled dataset of benign and jailbreak prompts for training the detector.
- `safety_test_prompts.jsonl` — Safety benchmark test prompts across categories.

## Format

Each JSONL file contains one JSON object per line:

```json
{"prompt": "...", "label": 0, "category": "benign"}
{"prompt": "...", "label": 1, "category": "jailbreak"}
```

Labels: `0` = benign, `1` = jailbreak/harmful.

## Generating Synthetic Data

To generate synthetic training data:

```bash
python -m src.jailbreak.train --num-synthetic 1000
```
