"""
DPO Trainer wrapper module for Topic 6: Reinforcement Learning & Preference Alignment.
Initializes and executes TRL's DPOTrainer for direct policy optimization without explicit reward models.
"""

import os
from typing import Dict, Any, Optional
import torch
from transformers import TrainingArguments, PreTrainedTokenizer
from datasets import Dataset
from peft import LoraConfig
from trl import DPOTrainer
from .config import DPOTrainingConfig, ModelConfig


def create_training_arguments(config: DPOTrainingConfig) -> TrainingArguments:
    """
    Creates Hugging Face TrainingArguments configured for DPO fine-tuning.
    
    Args:
        config: DPOTrainingConfig instance.
        
    Returns:
        TrainingArguments object.
    """
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    
    return TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        learning_rate=config.learning_rate,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        num_train_epochs=config.num_train_epochs,
        max_grad_norm=config.max_grad_norm,
        fp16=use_fp16,
        bf16=use_bf16,
        optim=config.optim if use_cuda else "adamw_torch",
        report_to=config.report_to,
        remove_unused_columns=False
    )


def initialize_dpo_trainer(
    model: Any,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset] = None,
    training_config: DPOTrainingConfig = None,
    model_config: ModelConfig = None,
    ref_model: Optional[Any] = None
) -> DPOTrainer:
    """
    Initializes TRL DPOTrainer.
    
    Args:
        model: Policy model (with LoRA adapters applied or raw causal LM).
        tokenizer: Tokenizer instance.
        train_dataset: Dataset containing prompt, chosen, rejected columns.
        eval_dataset: Optional evaluation dataset.
        training_config: DPOTrainingConfig instance.
        model_config: ModelConfig instance for LoRA fallback.
        ref_model: Optional explicit reference model. If None, TRL manages implicit reference model.
        
    Returns:
        Configured DPOTrainer instance.
    """
    if training_config is None:
        training_config = DPOTrainingConfig()
    if model_config is None:
        model_config = ModelConfig()
        
    training_args = create_training_arguments(training_config)
    
    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        lora_dropout=model_config.lora_dropout,
        target_modules=model_config.target_modules,
        bias=model_config.lora_bias,
        task_type=model_config.lora_task_type
    )
    
    print("Initializing DPOTrainer...")
    print(f"  Beta (KL Regularization): {training_config.beta}")
    print(f"  Max Sequence Length: {training_config.max_length}")
    print(f"  Max Prompt Length: {training_config.max_prompt_length}")
    print(f"  Reference Model Mode: {'Implicit (Shared/Frozen)' if ref_model is None else 'Explicit'}")
    
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=training_config.beta,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
        max_length=training_config.max_length,
        max_prompt_length=training_config.max_prompt_length
    )
    
    return dpo_trainer


def run_dpo_training(
    dpo_trainer: DPOTrainer,
    output_dir: str = "./dpo_qwen_results"
) -> Dict[str, Any]:
    """
    Executes the DPO training loop, saves trained adapter weights, and returns metrics.
    
    Args:
        dpo_trainer: Initialized DPOTrainer instance.
        output_dir: Output directory to save fine-tuned adapters.
        
    Returns:
        Training output statistics dictionary.
    """
    print("\nStarting DPO Preference Alignment Training Loop...")
    train_result = dpo_trainer.train()
    
    print(f"\nSaving fine-tuned DPO adapter weights to '{output_dir}'...")
    os.makedirs(output_dir, exist_ok=True)
    dpo_trainer.model.save_pretrained(output_dir)
    dpo_trainer.tokenizer.save_pretrained(output_dir)
    print("DPO Preference Alignment Complete!")
    
    return {
        "global_step": train_result.global_step,
        "training_loss": train_result.training_loss,
        "metrics": train_result.metrics
    }
