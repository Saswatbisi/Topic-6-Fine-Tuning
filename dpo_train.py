import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer


def main():
    # 1. Configuration & Hyperparameters
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # Lightweight base model for rapid execution
    output_dir = "./dpo_qwen_results"
    
    print(f"Loading tokenizer for {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Important for batched generation during training
    
    # 2. Load and Prepare Preference Dataset
    print("Loading preference dataset...")
    from src.dataset import load_preference_dataset
    dataset = load_preference_dataset()
    
    # Dataset format validation: requires 'prompt', 'chosen', 'rejected' keys
    print(f"Dataset loaded. Number of training samples: {len(dataset)}")
    print(f"Sample prompt format:\n{dataset[0]['prompt'][:200]}...")
    
    # 3. Configure Quantization (QLoRA)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        print("Loading base model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(model)
    else:
        print("CUDA not available. Loading base model on CPU (FP32)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
    
    # 4. Configure PEFT (LoRA)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # 5. Define Training Arguments for DPO
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=use_cuda,
        learning_rate=5e-5,
        logging_steps=10,
        save_steps=50,
        eval_steps=50,
        num_train_epochs=1,
        max_grad_norm=1.0,
        fp16=use_cuda and not torch.cuda.is_bf16_supported(),
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
        report_to="none",  # Change to "wandb" for experiment tracking
        remove_unused_columns=False,
    )
    
    # 6. Initialize DPOTrainer
    # TRL automatically manages the reference model via parameter sharing or freezing
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # If None, TRL creates an implicit reference model from the base model
        args=training_args,
        beta=0.1,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
        max_length=1024,
        max_prompt_length=512,
    )
    
    # 7. Execute Training Run
    print("Starting DPO training loop...")
    dpo_trainer.train()
    
    # 8. Save Optimized Adapter Weights
    print(f"Saving aligned model adapters to {output_dir}")
    dpo_trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("DPO Alignment Complete!")


if __name__ == "__main__":
    main()
