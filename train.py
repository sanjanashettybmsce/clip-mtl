"""Training utilities for CLIP-MTL multimodal intent detection."""

from __future__ import annotations

import torch
import numpy as np
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import KFold, StratifiedKFold

try:
    from .dataset import FakedditDataset, HatefulMemesDataset
    from .model import CLIPMTLModel, CLIPMTLLossFactory
except ImportError:
    from dataset import FakedditDataset, HatefulMemesDataset
    from model import CLIPMTLModel, CLIPMTLLossFactory


class CLIPMTLTrainer:
    """Class-based training utilities for CLIP-MTL multimodal intent detection."""

    @staticmethod
    def get_cv_targets(dataset):
        """Return CV targets for a dataset or a concatenation of datasets."""
        if hasattr(dataset, "get_cv_targets"):
            return dataset.get_cv_targets()

        if isinstance(dataset, ConcatDataset):
            combined_targets = []
            for sub_dataset in dataset.datasets:
                if not hasattr(sub_dataset, "get_cv_targets"):
                    raise ValueError("All concatenated datasets must implement get_cv_targets().")
                combined_targets.extend(sub_dataset.get_cv_targets())
            return combined_targets

        raise ValueError("Dataset must implement get_cv_targets() for K-fold splitting.")

    @staticmethod
    def build_training_dataset(
        train_tsv_path: str,
        max_samples: int | None = None,
        cache_dir: str | None = None,
        hateful_jsonl_path: str | None = None,
        hateful_image_dir: str | None = None,
        hateful_max_samples: int | None = None,
        hateful_cache_dir: str | None = None,
    ):
        """Build either a Fakeddit dataset or a concatenated Fakeddit+HatefulMemes dataset."""
        fakeddit_dataset = FakedditDataset(
            tsv_path=train_tsv_path,
            max_samples=max_samples,
            cache_dir=cache_dir,
        )

        if hateful_jsonl_path and hateful_image_dir:
            hateful_dataset = HatefulMemesDataset(
                jsonl_path=hateful_jsonl_path,
                image_dir=hateful_image_dir,
                max_samples=hateful_max_samples,
                cache_dir=hateful_cache_dir,
            )
            return ConcatDataset([fakeddit_dataset, hateful_dataset])

        return fakeddit_dataset

    @staticmethod
    def build_kfold_splits(dataset, n_splits: int = 5, seed: int = 42, stratified: bool = True):
        """Create train/validation index splits for K-fold cross-validation."""
        targets = np.asarray(CLIPMTLTrainer.get_cv_targets(dataset), dtype=int)
        indices = np.arange(len(dataset))

        unique_targets, target_counts = np.unique(targets, return_counts=True)
        use_stratified = stratified and len(unique_targets) > 1 and target_counts.min() >= n_splits

        splitter = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            if use_stratified
            else KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        )

        splits = []
        for train_indices, val_indices in splitter.split(indices, targets if use_stratified else None):
            splits.append((train_indices.tolist(), val_indices.tolist()))

        return splits

    @staticmethod
    def build_dataset_sample_weights(dataset, hateful_sampling_boost: float = 1.0):
        """Create per-sample weights with inverse-frequency balancing."""
        if not isinstance(dataset, ConcatDataset):
            return None

        weights = []
        for sub_dataset in dataset.datasets:
            sub_size = len(sub_dataset)
            if sub_size == 0:
                continue

            sub_weight = 1.0 / float(sub_size)
            if isinstance(sub_dataset, HatefulMemesDataset):
                sub_weight *= hateful_sampling_boost

            weights.extend([sub_weight] * sub_size)

        if not weights:
            return None

        return torch.DoubleTensor(weights)

    @staticmethod
    def build_fold_loaders(
        dataset,
        train_indices,
        val_indices,
        batch_size: int,
        use_weighted_sampling: bool = False,
        dataset_sample_weights: torch.Tensor | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        collate_fn=None,
    ):
        """Build DataLoaders for one K-fold split."""
        train_subset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)

        train_sampler = None
        train_shuffle = True
        if use_weighted_sampling and dataset_sample_weights is not None:
            train_weights = torch.DoubleTensor([float(dataset_sample_weights[idx]) for idx in train_indices])
            train_sampler = WeightedRandomSampler(
                weights=train_weights,
                num_samples=len(train_weights),
                replacement=True,
            )
            train_shuffle = False

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        return train_subset, val_subset, train_loader, val_loader

    @staticmethod
    def evaluate_loss(model, dataloader, criterion, device):
        """Compute mean validation loss for a dataloader."""
        model.eval()
        model.to(device)

        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                loss = criterion(logits, labels)
                total_loss += loss.item()
                total_batches += 1

        if total_batches == 0:
            return 0.0

        return total_loss / total_batches

    @staticmethod
    def build_train_components(
        train_tsv_path: str,
        max_samples: int | None = None,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        cache_dir: str | None = None,
        hateful_jsonl_path: str | None = None,
        hateful_image_dir: str | None = None,
        hateful_max_samples: int | None = None,
        hateful_cache_dir: str | None = None,
        use_weighted_sampling: bool = False,
        hateful_sampling_boost: float = 1.0,
        num_workers: int = 4,
        pin_memory: bool = True,
        collate_fn=None,
    ):
        """Build dataset, dataloader, model, optimizer, and criterion."""
        dataset = CLIPMTLTrainer.build_training_dataset(
            train_tsv_path=train_tsv_path,
            max_samples=max_samples,
            cache_dir=cache_dir,
            hateful_jsonl_path=hateful_jsonl_path,
            hateful_image_dir=hateful_image_dir,
            hateful_max_samples=hateful_max_samples,
            hateful_cache_dir=hateful_cache_dir,
        )

        sampler = None
        shuffle = True
        if use_weighted_sampling:
            sample_weights = CLIPMTLTrainer.build_dataset_sample_weights(
                dataset=dataset,
                hateful_sampling_boost=hateful_sampling_boost,
            )
            if sample_weights is not None:
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                )
                shuffle = False

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )

        model = CLIPMTLModel()
        optimizer = AdamW(model.parameters(), lr=learning_rate)
        criterion = CLIPMTLLossFactory.build()

        return dataset, dataloader, model, optimizer, criterion

    @staticmethod
    def train_one_epoch(model, dataloader, optimizer, criterion, device):
        """Run one training epoch and return mean loss."""
        model.train()
        model.to(device)

        total_loss = 0.0
        total_batches = 0

        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        if total_batches == 0:
            return 0.0

        return total_loss / total_batches

    @staticmethod
    def train_kfold(
        train_tsv_path: str,
        n_splits: int = 5,
        max_samples: int | None = None,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        cache_dir: str | None = None,
        num_epochs: int = 1,
        device: str | None = None,
        stratified: bool = True,
        hateful_jsonl_path: str | None = None,
        hateful_image_dir: str | None = None,
        hateful_max_samples: int | None = None,
        hateful_cache_dir: str | None = None,
        use_weighted_sampling: bool = False,
        hateful_sampling_boost: float = 1.0,
        num_workers: int = 4,
        pin_memory: bool = True,
        collate_fn=None,
    ):
        """Run K-fold cross-validation training for CLIP-MTL."""
        dataset = CLIPMTLTrainer.build_training_dataset(
            train_tsv_path=train_tsv_path,
            max_samples=max_samples,
            cache_dir=cache_dir,
            hateful_jsonl_path=hateful_jsonl_path,
            hateful_image_dir=hateful_image_dir,
            hateful_max_samples=hateful_max_samples,
            hateful_cache_dir=hateful_cache_dir,
        )

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        folds = CLIPMTLTrainer.build_kfold_splits(dataset, n_splits=n_splits, stratified=stratified)
        dataset_sample_weights = None
        if use_weighted_sampling:
            dataset_sample_weights = CLIPMTLTrainer.build_dataset_sample_weights(
                dataset=dataset,
                hateful_sampling_boost=hateful_sampling_boost,
            )

        results = []
        for fold_idx, (train_indices, val_indices) in enumerate(folds, start=1):
            _, _, train_loader, val_loader = CLIPMTLTrainer.build_fold_loaders(
                dataset,
                train_indices,
                val_indices,
                batch_size,
                use_weighted_sampling=use_weighted_sampling,
                dataset_sample_weights=dataset_sample_weights,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=collate_fn,
            )

            model = CLIPMTLModel().to(device)
            optimizer = AdamW(model.parameters(), lr=learning_rate)
            criterion = CLIPMTLLossFactory.build()

            best_val_loss = float("inf")
            history = {"train_loss": [], "val_loss": []}

            for _ in range(num_epochs):
                train_loss = CLIPMTLTrainer.train_one_epoch(model, train_loader, optimizer, criterion, device)
                val_loss = CLIPMTLTrainer.evaluate_loss(model, val_loader, criterion, device)

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

            results.append(
                {
                    "fold": fold_idx,
                    "train_size": len(train_indices),
                    "val_size": len(val_indices),
                    "best_val_loss": best_val_loss,
                    "history": history,
                }
            )

        return results


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    print("This module is ready for single-run or K-fold CLIP-MTL training.")
