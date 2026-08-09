"""
Configuration module for Topic 6: Reinforcement Learning & Preference Alignment.
Defines data structures and default hyperparameters for DPO training, QLoRA quantization,
dataset handling, and model setup.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class ModelConfig:
    """Configuration for base model loading and QLoRA quantization."""
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    device_map: str = "auto"
    
    # LoRA / PEFT Parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ])


@dataclass
class DatasetConfig:
    """Configuration for preference dataset loading and formatting."""
    dataset_name: str = "trl-lib/ultrafeedback_binarized"
    dataset_split: str = "train[:1000]"
    prompt_column: str = "prompt"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"


@dataclass
class DPOTrainingConfig:
    """Configuration for DPO Training and hyperparameter selection."""
    output_dir: str = "./dpo_qwen_results"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    learning_rate: float = 5e-5
    logging_steps: int = 10
    save_steps: int = 50
    eval_steps: int = 50
    num_train_epochs: float = 1.0
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    report_to: str = "none"
    
    # DPO Specific Parameters
    beta: float = 0.1  # Regularization parameter for KL penalty
    max_length: int = 1024
    max_prompt_length: int = 512
    ref_model_name: Optional[str] = None  # None instructs TRL to handle implicit reference model


@dataclass
class Topic6Config:
    """Master configuration aggregating model, dataset, and DPO training settings."""
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: DPOTrainingConfig = field(default_factory=DPOTrainingConfig)
