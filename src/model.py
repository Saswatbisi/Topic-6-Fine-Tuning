"""
Model loading and PEFT/LoRA setup module for Topic 6: Reinforcement Learning & Preference Alignment.
Supports 4-bit NF4 QLoRA quantization and parameter-efficient adapter application.
"""

from typing import Tuple, Optional
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer
)
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training
)
from .config import ModelConfig


def load_tokenizer(model_id: str, padding_side: str = "left") -> PreTrainedTokenizer:
    """
    Loads pretrained tokenizer and ensures pad token is set for batched processing.
    
    Args:
        model_id: Hugging Face model identifier or local path.
        padding_side: Padding side ('left' is recommended for batched generation in DPO).
        
    Returns:
        Configured tokenizer instance.
    """
    print(f"Loading tokenizer for '{model_id}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def get_quantization_config(config: ModelConfig) -> Optional[BitsAndBytesConfig]:
    """
    Constructs BitsAndBytesConfig for 4-bit NF4 QLoRA if CUDA is available.
    
    Args:
        config: ModelConfig specifying quantization settings.
        
    Returns:
        BitsAndBytesConfig instance or None if CUDA unavailable / quantization disabled.
    """
    if not config.load_in_4bit or not torch.cuda.is_available():
        if config.load_in_4bit and not torch.cuda.is_available():
            print("Warning: CUDA is not available. Skipping 4-bit quantization config.")
        return None
        
    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant
    )
    return bnb_config


def load_base_model(config: ModelConfig) -> PreTrainedModel:
    """
    Loads base Causal LM with optional 4-bit NF4 quantization.
    
    Args:
        config: ModelConfig instance.
        
    Returns:
        Base PreTrainedModel ready for PEFT wrapping.
    """
    print(f"Loading base Causal LM model '{config.model_id}'...")
    bnb_config = get_quantization_config(config)
    
    torch_dtype = (
        torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    
    kwargs = {
        "pretrained_model_name_or_path": config.model_id,
        "torch_dtype": torch_dtype
    }
    
    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config
        kwargs["device_map"] = config.device_map
    elif torch.cuda.is_available():
        kwargs["device_map"] = config.device_map
        
    model = AutoModelForCausalLM.from_pretrained(**kwargs)
    
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
        
    return model


def apply_lora_adapters(model: PreTrainedModel, config: ModelConfig) -> PeftModel:
    """
    Applies LoRA adapters to the base model according to specified target modules.
    
    Args:
        model: Base PreTrainedModel.
        config: ModelConfig containing LoRA parameters.
        
    Returns:
        PeftModel with trainable adapter layers.
    """
    print("Configuring PEFT (LoRA) adapters...")
    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias=config.lora_bias,
        task_type=config.lora_task_type
    )
    
    peft_model = get_peft_model(model, peft_config)
    
    trainable_params, all_params = peft_model.get_nb_trainable_parameters()
    pct = (trainable_params / all_params) * 100
    print(f"PEFT LoRA applied successfully. Trainable params: {trainable_params:,} / {all_params:,} ({pct:.2f}%)")
    
    return peft_model


def load_model_and_tokenizer(config: ModelConfig) -> Tuple[PeftModel, PreTrainedTokenizer]:
    """
    Convenience function to load tokenizer, base model, and apply LoRA adapters in one step.
    
    Args:
        config: ModelConfig instance.
        
    Returns:
        Tuple of (PeftModel, PreTrainedTokenizer).
    """
    tokenizer = load_tokenizer(config.model_id, padding_side="left")
    base_model = load_base_model(config)
    model = apply_lora_adapters(base_model, config)
    return model, tokenizer
