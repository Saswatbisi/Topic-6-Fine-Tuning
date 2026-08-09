"""
Dataset module for Topic 6: Reinforcement Learning & Preference Alignment.
Handles loading, format validation, and preprocessing for DPO preference datasets.
"""

from typing import Dict, Any, Tuple
from datasets import load_dataset, Dataset
from .config import DatasetConfig


def prepare_preference_dataset(dataset: Dataset) -> Dataset:
    """
    Standardizes preference dataset into 'prompt', 'chosen', and 'rejected' string columns.
    Converts conversational list-of-dicts (e.g. ultrafeedback_binarized) into text triplets.
    """
    features = dataset.column_names
    if "prompt" in features and "chosen" in features and "rejected" in features:
        first_sample = dataset[0]
        if isinstance(first_sample["prompt"], str) and isinstance(first_sample["chosen"], str):
            return dataset

    def _extract_triplet(example):
        chosen_item = example.get("chosen")
        rejected_item = example.get("rejected")
        prompt_item = example.get("prompt")

        if prompt_item is not None and isinstance(prompt_item, str):
            prompt_str = prompt_item
        elif isinstance(chosen_item, list) and len(chosen_item) > 0:
            prompt_str = chosen_item[0].get("content", "")
        else:
            prompt_str = str(prompt_item or "")

        if isinstance(chosen_item, list) and len(chosen_item) > 1:
            chosen_str = chosen_item[1].get("content", "")
        else:
            chosen_str = str(chosen_item or "")

        if isinstance(rejected_item, list) and len(rejected_item) > 1:
            rejected_str = rejected_item[1].get("content", "")
        else:
            rejected_str = str(rejected_item or "")

        return {
            "prompt": prompt_str,
            "chosen": chosen_str,
            "rejected": rejected_str
        }

    return dataset.map(_extract_triplet)


def load_preference_dataset(config: DatasetConfig = None) -> Dataset:
    """
    Loads preference dataset from Hugging Face Datasets hub or local path and formats columns.
    
    Args:
        config: DatasetConfig instance specifying name, split, and column mappings.
        
    Returns:
        Hugging Face Dataset instance containing formatted preference pairs.
    """
    if config is None:
        config = DatasetConfig()
        
    print(f"Loading preference dataset '{config.dataset_name}' (split: '{config.dataset_split}')...")
    raw_dataset = load_dataset(config.dataset_name, split=config.dataset_split)
    dataset = prepare_preference_dataset(raw_dataset)
    validate_preference_dataset(dataset, config)
    print(f"Dataset successfully loaded. Total training samples: {len(dataset)}")
    return dataset


def validate_preference_dataset(dataset: Dataset, config: DatasetConfig = None) -> bool:
    """
    Validates that dataset contains required triplet keys (prompt, chosen, rejected).
    
    Args:
        dataset: The loaded dataset.
        config: Optional DatasetConfig specifying column names.
        
    Returns:
        True if validation passes.
        
    Raises:
        ValueError: If required columns are missing from the dataset.
    """
    if config is None:
        config = DatasetConfig()
        
    required_keys = [config.prompt_column, config.chosen_column, config.rejected_column]
    features = dataset.column_names
    
    missing = [key for key in required_keys if key not in features]
    if missing:
        raise ValueError(
            f"Preference dataset missing required columns: {missing}. "
            f"Available columns: {features}"
        )
        
    # Check sample data structure
    first_sample = dataset[0]
    for key in required_keys:
        if first_sample[key] is None:
            raise ValueError(f"Found None value in required dataset column '{key}' at index 0.")
            
    return True


def format_preference_triplet(prompt: str, chosen: str, rejected: str) -> Dict[str, str]:
    """
    Formats individual prompt, chosen, and rejected strings into standard dictionary format.
    
    Args:
        prompt: User input prompt string.
        chosen: Preferred completion string.
        rejected: Dispreferred completion string.
        
    Returns:
        Dictionary formatted for DPO Trainer.
    """
    return {
        "prompt": str(prompt).strip(),
        "chosen": str(chosen).strip(),
        "rejected": str(rejected).strip()
    }


def compute_dataset_statistics(dataset: Dataset, config: DatasetConfig = None) -> Dict[str, Any]:
    """
    Computes summary length statistics for prompt, chosen, and rejected texts.
    
    Args:
        dataset: Preference dataset.
        config: DatasetConfig instance.
        
    Returns:
        Dictionary containing character length metrics.
    """
    if config is None:
        config = DatasetConfig()
        
    prompt_lens = [len(str(x[config.prompt_column])) for x in dataset]
    chosen_lens = [len(str(x[config.chosen_column])) for x in dataset]
    rejected_lens = [len(str(x[config.rejected_column])) for x in dataset]
    
    return {
        "num_samples": len(dataset),
        "avg_prompt_chars": sum(prompt_lens) / max(len(prompt_lens), 1),
        "avg_chosen_chars": sum(chosen_lens) / max(len(chosen_lens), 1),
        "avg_rejected_chars": sum(rejected_lens) / max(len(rejected_lens), 1),
        "max_prompt_chars": max(prompt_lens, default=0),
        "max_chosen_chars": max(chosen_lens, default=0),
        "max_rejected_chars": max(rejected_lens, default=0),
    }
