"""
Main CLI entry point for Topic 6: Reinforcement Learning & Preference Alignment.
Provides unified flags for training, evaluation, environment diagnostics, dataset inspection, and testing.
"""

import sys
import unittest
import argparse
from src.utils import verify_environment
from src.dataset import load_preference_dataset, compute_dataset_statistics
from src.evaluator import verify_dpo_alignment
import dpo_train
import verify_dpo


def main():
    parser = argparse.ArgumentParser(
        description="Topic 6: Reinforcement Learning & Preference Alignment (DPO, RLHF, QLoRA, TRL)"
    )
    parser.add_argument("--train", action="store_true", help="Run DPO fine-tuning pipeline")
    parser.add_argument("--verify", action="store_true", help="Run DPO alignment verification on test prompt")
    parser.add_argument("--test-dataset", action="store_true", help="Load and print preference dataset metrics")
    parser.add_argument("--verify-env", action="store_true", help="Run system & hardware diagnostics")
    parser.add_argument("--run-tests", action="store_true", help="Execute automated unittest suite")

    args = parser.parse_args()

    if len(sys.argv) == 1:
        parser.print_help()
        return

    if args.verify_env:
        verify_environment()

    if args.test_dataset:
        print("\n--- Testing Preference Dataset Loading & Validation ---")
        dataset = load_preference_dataset()
        stats = compute_dataset_statistics(dataset)
        print("\nPreference Dataset Summary Statistics:")
        for key, val in stats.items():
            print(f"  {key}: {val}")

    if args.train:
        print("\n--- Starting DPO Fine-Tuning Run ---")
        dpo_train.main()

    if args.verify:
        print("\n--- Running DPO Alignment Verification ---")
        verify_dpo.verify_alignment()

    if args.run_tests:
        print("\n--- Running Automated Verification Unit Test Suite ---")
        loader = unittest.TestLoader()
        suite = loader.discover("tests")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        if not result.wasSuccessful():
            sys.exit(1)


if __name__ == "__main__":
    main()
