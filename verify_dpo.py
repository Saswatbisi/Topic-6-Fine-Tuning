import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def verify_alignment():
    base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter_dir = "./dpo_qwen_results"
    
    print("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    use_cuda = torch.cuda.is_available()
    torch_dtype = (
        torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported()
        else (torch.float16 if use_cuda else torch.float32)
    )
    
    kwargs = {"torch_dtype": torch_dtype}
    if use_cuda:
        kwargs["device_map"] = "auto"
        
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        **kwargs
    )
    
    print("Loading DPO fine-tuned LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    
    test_prompt = "Explain quantum computing in simple terms to a ten-year-old child."
    formatted_prompt = f"User: {test_prompt}\nAssistant:"
    
    device = next(model.parameters()).device
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    
    print(f"\n--- Testing Aligned Model Output ---")
    print(f"Prompt: {test_prompt}\n")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(decoded_output)


if __name__ == "__main__":
    verify_alignment()
