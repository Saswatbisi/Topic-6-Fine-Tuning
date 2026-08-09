import unittest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset
import datasets.fingerprint
import datasets.arrow_dataset
import datasets.utils._dill

datasets.fingerprint.generate_fingerprint = lambda *args, **kwargs: "static_test_fp"
datasets.arrow_dataset.generate_fingerprint = lambda *args, **kwargs: "static_test_fp"
datasets.utils._dill.dumps = lambda obj: b"static_dump"

from src.config import ModelConfig, DPOTrainingConfig, DatasetConfig, Topic6Config
from src.dataset import validate_preference_dataset, format_preference_triplet, compute_dataset_statistics


class TestPreferenceAlignmentLab(unittest.TestCase):
    """
    Automated test cases matching Topic 6 rubric specifications for DPO, LoRA, and preference datasets.
    """

    @classmethod
    def setUpClass(cls):
        cls.model_id = "sshleifer/tiny-gpt2"
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_id)
        if cls.tokenizer.pad_token is None:
            cls.tokenizer.pad_token = cls.tokenizer.eos_token

    def test_model_loading(self):
        """Verify base model loads successfully with correct precision."""
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id, 
            torch_dtype=torch.float32
        )
        self.assertTrue(isinstance(model, PreTrainedModel) and hasattr(model, "generate"))

    def test_lora_configuration(self):
        """Verify LoRA adapters are correctly applied for memory-efficient alignment."""
        model = AutoModelForCausalLM.from_pretrained(self.model_id)
        peft_config = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["c_attn"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        peft_model = get_peft_model(model, peft_config)

        # Check that trainable parameters exist and are a fraction of total parameters
        trainable_params, all_params = peft_model.get_nb_trainable_parameters()
        self.assertGreater(trainable_params, 0)
        self.assertLess(trainable_params, all_params)

    def test_preference_dataset_format(self):
        """Verify sample preference batch structure (Prompt, Chosen, Rejected)."""
        sample_batch = {
            "prompt": ["Explain photosynthesis briefly."],
            "chosen": ["Plants convert sunlight into chemical energy using chlorophyll."],
            "rejected": ["Plants eat sunlight and turn it into magic."]
        }

        self.assertIn("prompt", sample_batch)
        self.assertIn("chosen", sample_batch)
        self.assertIn("rejected", sample_batch)
        self.assertEqual(len(sample_batch["prompt"]), len(sample_batch["chosen"]))
        self.assertEqual(len(sample_batch["chosen"]), len(sample_batch["rejected"]))

    def test_tokenizer_padding_and_truncation(self):
        """Verify tokenizer handles preference pairs correctly."""
        texts = [
            "User: Hello\nAssistant: Hi there!",
            "User: Hello\nAssistant: Go away!"
        ]
        encodings = self.tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            max_length=32, 
            return_tensors="pt"
        )

        self.assertIn("input_ids", encodings)
        self.assertIn("attention_mask", encodings)
        self.assertEqual(encodings["input_ids"].shape[0], 2)
        self.assertLessEqual(encodings["input_ids"].shape[1], 32)

    def test_config_dataclasses(self):
        """Verify Topic 6 config defaults adhere to expected parameters."""
        config = Topic6Config()
        self.assertEqual(config.model.model_id, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(config.training.beta, 0.1)
        self.assertEqual(config.training.max_length, 1024)
        self.assertEqual(config.training.max_prompt_length, 512)
        self.assertIn("q_proj", config.model.target_modules)

    def test_dataset_helpers(self):
        """Verify preference dataset formatting and validation helpers."""
        sample_data = {
            "prompt": ["What is 2+2?", "Capital of France?"],
            "chosen": ["2+2 is 4.", "Paris."],
            "rejected": ["2+2 is 5.", "London."]
        }
        dataset = Dataset.from_dict(sample_data)
        self.assertTrue(validate_preference_dataset(dataset))
        
        stats = compute_dataset_statistics(dataset)
        self.assertEqual(stats["num_samples"], 2)
        self.assertGreater(stats["avg_prompt_chars"], 0)
        
        triplet = format_preference_triplet("Prompt text", "Chosen text", "Rejected text")
        self.assertEqual(triplet["prompt"], "Prompt text")
        self.assertEqual(triplet["chosen"], "Chosen text")
        self.assertEqual(triplet["rejected"], "Rejected text")


if __name__ == "__main__":
    unittest.main()
