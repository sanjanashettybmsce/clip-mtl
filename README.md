# CLIP-MTL Module

Dedicated module for multimodal intent detection with CLIP-based multi-task learning.

## Files

- `model.py`: CLIPMTLModel with shared CLIP encoder and 6 task heads
- `dataset.py`: dataset loaders for Fakeddit and Facebook Hateful Memes
- `train.py`: training utilities (DataLoader/model/optimizer/loss + 1 epoch trainer)
- `__init__.py`: package exports

## Label Order

`[malicious, polarization, call_to_action, sarcasm, humor, virality]`

## Quick Start

```python
from clip_mtl import CLIPMTLModel, CLIPMTLLossFactory, FakedditDataset, CLIPMTLTrainer

# Dataset
train_dataset = FakedditDataset("path/to/train.tsv", max_samples=5000)

# Model + loss
model = CLIPMTLModel()
criterion = CLIPMTLLossFactory.build()  # BCEWithLogitsLoss

# Trainer helpers
dataset, dataloader, model, optimizer, criterion = CLIPMTLTrainer.build_train_components(
	train_tsv_path="path/to/train.tsv",
)
```

## Dataset Sources

This module expects local dataset files. A code-only `git clone` of the Fakeddit repository is usually not enough.

- Fakeddit (text/metadata TSV files): https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm?usp=sharing
- Fakeddit repository (documentation and scripts): https://github.com/entitize/Fakeddit
- Facebook Hateful Memes (Kaggle): https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset

For `FakedditDataset`, the TSV must include at least these columns:

- `clean_title`
- `image_url`
- `6_way_label`

## Facebook Hateful Memes Usage

```python
from clip_mtl import HatefulMemesDataset, IntentMapper

dataset = HatefulMemesDataset(
	jsonl_path="data/train.jsonl",
	image_dir="data/",
	max_samples=2000,
)

sample = dataset[0]
print(sample["pixel_values"].shape)
print(sample["input_ids"].shape)
print(sample["labels"])  # [malicious, polarization, cta, sarcasm, humor, virality]
print(IntentMapper.LABEL_ORDER)
```

## Combined Training (Fakeddit + Hateful Memes)

`train.py` can now build a concatenated training dataset from both sources.
If `hateful_jsonl_path` and `hateful_image_dir` are provided, it uses:

- `ConcatDataset([FakedditDataset, HatefulMemesDataset])`

Otherwise, it falls back to `FakedditDataset` only.

Example:

```python
from clip_mtl import CLIPMTLTrainer

dataset, dataloader, model, optimizer, criterion = CLIPMTLTrainer.build_train_components(
	train_tsv_path="path/to/fakeddit_train.tsv",
	hateful_jsonl_path="path/to/hateful_memes/train.jsonl",
	hateful_image_dir="path/to/hateful_memes/",
	max_samples=5000,
	hateful_max_samples=5000,
)
```

### Weighted Sampling (Recommended for Combined Training)

Use weighted sampling to avoid bias toward whichever dataset is larger.

```python
dataset, dataloader, model, optimizer, criterion = CLIPMTLTrainer.build_train_components(
	train_tsv_path="path/to/fakeddit_train.tsv",
	hateful_jsonl_path="path/to/hateful_memes/train.jsonl",
	hateful_image_dir="path/to/hateful_memes/",
	max_samples=5000,
	hateful_max_samples=2000,
	use_weighted_sampling=True,
	hateful_sampling_boost=1.0,  # Set to 2.0 to oversample hateful data further.
)
```

When `use_weighted_sampling=True` and both datasets are concatenated:

- `WeightedRandomSampler` is used
- `shuffle` is disabled in the DataLoader
- Sample weights are inverse to dataset size
