"""Dataset loaders for CLIP-MTL training."""

from __future__ import annotations

import hashlib
import json
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPProcessor


class IntentMapper:
    """Class-based intent mapping helpers shared by both datasets."""

    LABEL_ORDER = [
        "malicious",
        "polarization",
        "call_to_action",
        "sarcasm",
        "humor",
        "virality",
    ]

    @staticmethod
    def hateful_to_intents(label: int) -> List[int]:
        """Map Facebook Hateful Memes binary labels to the CLIP-MTL intent vector."""
        if int(label) == 1:
            return [1, 0, 0, 0, 0, 0]
        return [0, 0, 0, 0, 0, 0]

    @staticmethod
    def sixway_to_intents(label: int) -> List[int]:
        """Map Fakeddit 6-way labels to the CLIP-MTL intent vector."""
        mapping = {
            0: [0, 0, 0, 0, 0, 0],  # True
            1: [0, 0, 0, 1, 1, 0],  # Satire -> sarcasm + humor
            2: [0, 1, 0, 0, 0, 0],  # False Connection -> polarization
            3: [1, 0, 0, 0, 0, 0],  # Manipulated -> malicious
            4: [1, 1, 0, 0, 0, 0],  # Misleading -> malicious + polarization
            5: [1, 0, 0, 0, 0, 1],  # Imposter -> malicious + virality
        }
        return mapping.get(int(label), [0, 0, 0, 0, 0, 0])


INTENT_LABEL_ORDER = IntentMapper.LABEL_ORDER


class FakedditDataset(Dataset):
    """PyTorch Dataset for Fakeddit TSV data with CLIP preprocessing."""

    def __init__(
        self,
        tsv_path: str,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None,
        processor_name: str = "openai/clip-vit-base-patch32",
        processor: Optional[CLIPProcessor] = None,
        request_timeout: int = 5,
        max_cache_size_gb: float = 5.0,
        max_text_length: Optional[int] = None,
        debug: bool = False,
    ) -> None:
        self.df = pd.read_csv(tsv_path, sep="\t", nrows=max_samples)

        required_cols = {"clean_title", "image_url", "6_way_label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in TSV: {sorted(missing)}")

        self.processor = processor if processor is not None else CLIPProcessor.from_pretrained(processor_name)
        self.timeout = request_timeout
        self.session = requests.Session()
        self.headers = {"User-Agent": "Mozilla/5.0 (compatible; FakedditDataset/1.0)"}
        self.max_cache_size_bytes = int(max_cache_size_gb * (1024 ** 3))
        self.max_text_length = max_text_length
        self.debug = debug
        self.failed_images = 0

        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.fallback_image = Image.new("RGB", (224, 224), color=(0, 0, 0))

    def __len__(self) -> int:
        return len(self.df)

    def get_cv_targets(self) -> List[int]:
        """Return single-label targets for K-fold splitting."""
        return self.df["6_way_label"].astype(int).tolist()

    def _cache_path(self, image_url: str) -> Path:
        assert self.cache_dir is not None
        image_hash = hashlib.md5(image_url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{image_hash}.jpg"

    def _enforce_cache_limit(self) -> None:
        if self.cache_dir is None:
            return

        files = [p for p in self.cache_dir.glob("*.jpg") if p.is_file()]
        if not files:
            return

        total_size = sum(p.stat().st_size for p in files)
        if total_size <= self.max_cache_size_bytes:
            return

        files.sort(key=lambda p: p.stat().st_mtime)
        for file_path in files:
            try:
                file_size = file_path.stat().st_size
                file_path.unlink(missing_ok=True)
                total_size -= file_size
                if total_size <= self.max_cache_size_bytes:
                    break
            except OSError:
                continue

    def _load_image(self, image_url: str) -> Image.Image:
        if not isinstance(image_url, str) or not image_url.strip():
            self.failed_images += 1
            if self.failed_images % 100 == 0:
                print(f"Failed images: {self.failed_images}")
            return self.fallback_image

        image_url = image_url.strip()

        if self.cache_dir is not None:
            cache_path = self._cache_path(image_url)
            if cache_path.exists():
                try:
                    return Image.open(cache_path).convert("RGB")
                except Exception:
                    pass

        for _ in range(2):
            try:
                response = self.session.get(
                    image_url,
                    timeout=5,
                    headers=self.headers,
                )
                response.raise_for_status()
                image = Image.open(BytesIO(response.content)).convert("RGB")
                image = image.resize((224, 224))

                if self.cache_dir is not None:
                    self._enforce_cache_limit()
                    cache_path = self._cache_path(image_url)
                    image.save(cache_path, format="JPEG", quality=70)

                return image
            except Exception:
                time.sleep(0.05)
                continue

        self.failed_images += 1
        if self.failed_images % 100 == 0:
            print(f"Failed images: {self.failed_images}")
        if self.debug:
            print(f"Image download failed after retries: {image_url}")
        return self.fallback_image

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        text = row.get("clean_title", "")
        if pd.isna(text):
            text = ""
        text = str(text).strip()
        if self.max_text_length is not None:
            text = text[: self.max_text_length]

        image_url = row.get("image_url", "")
        image = self._load_image(image_url)

        label = row.get("6_way_label", 0)
        labels = torch.tensor(IntentMapper.sixway_to_intents(int(label)), dtype=torch.float32)

        encoding = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        return {
            "pixel_values": encoding["pixel_values"].squeeze(0),
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels,
        }


class HatefulMemesDataset(Dataset):
    """PyTorch Dataset for Facebook Hateful Memes with CLIP preprocessing."""

    def __init__(
        self,
        jsonl_path: str,
        image_dir: str,
        max_samples: Optional[int] = None,
        processor_name: str = "openai/clip-vit-base-patch32",
        processor: Optional[CLIPProcessor] = None,
        cache_dir: Optional[str] = None,
        image_size: int = 224,
        max_cache_size_gb: float = 5.0,
        max_text_length: Optional[int] = None,
        debug: bool = False,
    ) -> None:
        self.image_dir = image_dir
        self.data: List[Dict[str, object]] = []
        self.processor = processor if processor is not None else CLIPProcessor.from_pretrained(processor_name)
        self.image_size = image_size
        self.max_cache_size_bytes = int(max_cache_size_gb * (1024 ** 3))
        self.max_text_length = max_text_length
        self.debug = debug
        self.failed_images = 0

        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.fallback_image = Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))

        with open(jsonl_path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Keep only required fields and apply safe defaults.
                self.data.append(
                    {
                        "img": sample.get("img", ""),
                        "text": sample.get("text", ""),
                        "label": int(sample.get("label", 0)),
                    }
                )

                if max_samples is not None and len(self.data) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.data)

    def get_cv_targets(self) -> List[int]:
        """Return binary labels for K-fold splitting."""
        return [int(sample.get("label", 0)) for sample in self.data]

    def _cache_path(self, img_relative_path: str) -> Path:
        assert self.cache_dir is not None
        image_hash = hashlib.md5(img_relative_path.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{image_hash}.jpg"

    def _enforce_cache_limit(self) -> None:
        if self.cache_dir is None:
            return

        files = [p for p in self.cache_dir.glob("*.jpg") if p.is_file()]
        if not files:
            return

        total_size = sum(p.stat().st_size for p in files)
        if total_size <= self.max_cache_size_bytes:
            return

        files.sort(key=lambda p: p.stat().st_mtime)
        for file_path in files:
            try:
                file_size = file_path.stat().st_size
                file_path.unlink(missing_ok=True)
                total_size -= file_size
                if total_size <= self.max_cache_size_bytes:
                    break
            except OSError:
                continue

    def _load_image(self, img_relative_path: str) -> Image.Image:
        if not isinstance(img_relative_path, str):
            self.failed_images += 1
            if self.failed_images % 100 == 0:
                print(f"Failed images: {self.failed_images}")
            return self.fallback_image

        img_relative_path = img_relative_path.strip()
        if not img_relative_path:
            self.failed_images += 1
            if self.failed_images % 100 == 0:
                print(f"Failed images: {self.failed_images}")
            return self.fallback_image

        if self.cache_dir is not None:
            cached_path = self._cache_path(img_relative_path)
            if cached_path.exists():
                try:
                    return Image.open(cached_path).convert("RGB")
                except Exception:
                    pass

        img_path = os.path.join(self.image_dir, img_relative_path)
        try:
            image = Image.open(img_path).convert("RGB")
            image = image.resize((224, 224))
            if self.cache_dir is not None:
                self._enforce_cache_limit()
                cached_path = self._cache_path(img_relative_path)
                image.save(cached_path, format="JPEG", quality=70)
            return image
        except Exception:
            self.failed_images += 1
            if self.failed_images % 100 == 0:
                print(f"Failed images: {self.failed_images}")
            if self.debug:
                print(f"Image file load failed: {img_path}")
            return self.fallback_image

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        text = sample.get("text", "")
        if text is None:
            text = ""
        text = str(text).strip()
        if self.max_text_length is not None:
            text = text[: self.max_text_length]

        img_relative_path = str(sample.get("img", ""))
        image = self._load_image(img_relative_path)

        label = int(sample.get("label", 0))
        labels = torch.tensor(IntentMapper.hateful_to_intents(label), dtype=torch.float32)

        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        pixel_values = inputs["pixel_values"].squeeze(0)
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    dataset = FakedditDataset("train.tsv", max_samples=5000, cache_dir="cache/")
    sample = dataset[0]

    loader = DataLoader(dataset, batch_size=16, num_workers=4, pin_memory=True)
    print("Batches available:", len(loader))

    print("Intent order:", IntentMapper.LABEL_ORDER)
    print(sample["pixel_values"].shape)
    print(sample["input_ids"].shape)
    print(sample["labels"])

    # Example usage for Facebook Hateful Memes
    hateful_dataset = HatefulMemesDataset(
        jsonl_path="data/train.jsonl",
        image_dir="data/",
        max_samples=2000,
    )
    hateful_sample = hateful_dataset[0]

    print(hateful_sample["pixel_values"].shape)
    print(hateful_sample["input_ids"].shape)
    print(hateful_sample["labels"])
