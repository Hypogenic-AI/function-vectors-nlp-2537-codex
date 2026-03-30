# Downloaded Datasets

This directory contains datasets for summarization experiments. Data files are not intended for git commits; see `.gitignore`.

## Dataset 1: CNN/DailyMail (subset)

### Overview
- Source: Hugging Face `cnn_dailymail` config `3.0.0`
- Size downloaded: train (2000), validation (500), test (500)
- Format: Hugging Face `DatasetDict` (Arrow)
- Task: single-document abstractive summarization
- Location: `datasets/cnn_dailymail_3_0_0/`
- License: see dataset card on Hugging Face

### Download Instructions

Using Hugging Face (recommended):
```python
from datasets import load_dataset, DatasetDict

ds = load_dataset("cnn_dailymail", "3.0.0")
out = DatasetDict({
    "train": ds["train"].select(range(2000)),
    "validation": ds["validation"].select(range(500)),
    "test": ds["test"].select(range(500)),
})
out.save_to_disk("datasets/cnn_dailymail_3_0_0")
```

### Loading the Dataset
```python
from datasets import load_from_disk

ds = load_from_disk("datasets/cnn_dailymail_3_0_0")
```

### Sample Data
- Saved at `datasets/cnn_dailymail_3_0_0/samples/samples.json`

## Dataset 2: XSum (subset)

### Overview
- Source: Hugging Face `xsum`
- Size downloaded: train (2000), validation (500), test (500)
- Format: Hugging Face `DatasetDict` (Arrow)
- Task: extreme abstractive summarization
- Location: `datasets/xsum/`
- License: see dataset card on Hugging Face

### Download Instructions

```python
from datasets import load_dataset, DatasetDict

ds = load_dataset("xsum")
out = DatasetDict({
    "train": ds["train"].select(range(2000)),
    "validation": ds["validation"].select(range(500)),
    "test": ds["test"].select(range(500)),
})
out.save_to_disk("datasets/xsum")
```

### Loading the Dataset
```python
from datasets import load_from_disk

ds = load_from_disk("datasets/xsum")
```

### Sample Data
- Saved at `datasets/xsum/samples/samples.json`

## Dataset 3: SAMSum

### Overview
- Source: Hugging Face `knkarthick/samsum`
- Size downloaded: train (14731), validation (818), test (819)
- Format: Hugging Face `DatasetDict` (Arrow)
- Task: dialogue summarization
- Location: `datasets/samsum/`
- License: see dataset card on Hugging Face

### Download Instructions

```python
from datasets import load_dataset

ds = load_dataset("knkarthick/samsum")
ds.save_to_disk("datasets/samsum")
```

### Loading the Dataset
```python
from datasets import load_from_disk

ds = load_from_disk("datasets/samsum")
```

### Sample Data
- Saved at `datasets/samsum/samples/samples.json`

## Quick Validation Performed
- Loaded each dataset with `datasets.load_dataset`.
- Saved to disk and reloaded with `load_from_disk`.
- Verified core schema fields:
  - CNN/DailyMail: `article`, `highlights`, `id`
  - XSum: `document`, `summary`, `id`
  - SAMSum: `dialogue`, `summary`, `id`
