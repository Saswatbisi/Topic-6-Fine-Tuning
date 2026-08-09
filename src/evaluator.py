"""
Evaluator module for Topic 6: Reinforcement Learning & Preference Alignment.
Provides inference pipelines to evaluate and compare base vs DPO-aligned models.
"""

from typing import Dict, Any, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from peft import PeftModel


class DPOEvaluator:
    """
    Evaluator for DPO aligned models. Loads fine-tuned LoRA adapters and runs text generation.
    """
    
    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir: str = "./dpo_qwen_results",
        device_map: str = "auto"
    ):
        self.base_model_id = base_model_id
        self.adapter_dir = adapter_dir
        self.device_map = device_map
        self.model = None
        self.tokenizer = None

    def load_aligned_model(self):
        """Loads tokenizer, base model, and DPO fine-tuned LoRA adapters."""
        print(f"Loading tokenizer from adapter path '{self.adapter_dir}'...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_dir)
        except Exception:
            print(f"Falling back to base model tokenizer '{self.base_model_id}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
            
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        use_cuda = torch.cuda.is_available()
        torch_dtype = (
            torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported()
            else (torch.float16 if use_cuda else torch.float32)
        )
        
        print(f"Loading base model '{self.base_model_id}'...")
        kwargs = {"torch_dtype": torch_dtype}
        if use_cuda:
            kwargs["device_map"] = self.device_map
            
        base_model = AutoModelForCausalLM.from_pretrained(self.base_model_id, **kwargs)
        
        print(f"Loading fine-tuned DPO adapters from '{self.adapter_dir}'...")
        self.model = PeftModel.from_pretrained(base_model, self.adapter_dir)
        self.model.eval()
        print("Aligned DPO model successfully loaded!")

    def generate_response(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generates completion for a given user prompt.
        
        Args:
            prompt: User prompt text.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            do_sample: Whether to sample or decode greedily.
            
        Returns:
            Decoded response string.
        """
        if self.model is None or self.tokenizer is None:
            self.load_aligned_model()
            
        formatted_prompt = f"User: {prompt}\nAssistant:"
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded


def verify_dpo_alignment(
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    adapter_dir: str = "./dpo_qwen_results",
    test_prompt: str = "Explain quantum computing in simple terms to a ten-year-old child."
) -> str:
    """
    Standalone function to run alignment verification on a test prompt.
    
    Args:
        base_model_id: Base model ID.
        adapter_dir: Directory containing DPO LoRA adapters.
        test_prompt: Verification prompt text.
        
    Returns:
        Generated model output string.
    """
    evaluator = DPOEvaluator(base_model_id=base_model_id, adapter_dir=adapter_dir)
    print(f"\n--- Running Alignment Verification ---")
    print(f"Prompt: {test_prompt}\n")
    output = evaluator.generate_response(test_prompt)
    print("--- Aligned Model Output ---")
    print(output)
    return output
