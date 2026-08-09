"""
Utility module for Topic 6: Reinforcement Learning & Preference Alignment.
Provides system diagnostics, environment verification, and logging helpers.
"""

from typing import Dict, Any
import torch
import transformers
import peft
import trl


def verify_environment() -> Dict[str, Any]:
    """
    Verifies PyTorch, CUDA, and ecosystem library versions for DPO preference alignment.
    
    Returns:
        Dictionary containing version and hardware information.
    """
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU Only"
    bf16_supported = torch.cuda.is_bf16_supported() if cuda_available else False
    
    # Try importing bitsandbytes
    try:
        import bitsandbytes as bnb
        bnb_version = getattr(bnb, "__version__", "Installed")
    except ImportError:
        bnb_version = "Not Installed"
        
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "bf16_supported": bf16_supported,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "trl_version": trl.__version__,
        "bitsandbytes_version": bnb_version
    }
    
    print("=" * 60)
    print("      ENVIRONMENT & HARDWARE VERIFICATION DIAGNOSTICS      ")
    print("=" * 60)
    print(f"PyTorch Version:         {info['pytorch_version']}")
    print(f"CUDA Available:          {info['cuda_available']}")
    print(f"Device Name:             {info['device_name']}")
    print(f"BFloat16 Supported:      {info['bf16_supported']}")
    print(f"Transformers Version:    {info['transformers_version']}")
    print(f"PEFT Version:            {info['peft_version']}")
    print(f"TRL Version:             {info['trl_version']}")
    print(f"BitsAndBytes Version:    {info['bitsandbytes_version']}")
    print("=" * 60)
    
    return info
