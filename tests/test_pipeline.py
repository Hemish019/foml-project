"""Offline checks for data splitting, prompt labels, and comparison."""
import unittest

from src.compare import compare
from src.data import split_indices
from src.prompts import encode_example, format_prompt


class FakeTokenizer:
    eos_token_id = 99

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(char) % 90 + 1 for char in text]}


class PipelineTests(unittest.TestCase):
    def test_split_is_repeatable_and_disjoint(self):
        train, validation = split_indices(1000, 0.2, 42)
        self.assertEqual((len(train), len(validation)), (800, 200))
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train + validation), set(range(1000)))
        self.assertEqual((train, validation), split_indices(1000, 0.2, 42))

    def test_response_labels_mask_prompt(self):
        encoded = encode_example(FakeTokenizer(), {"instruction": "Help", "response": "Done"}, 128)
        self.assertIn("Help", format_prompt("Help"))
        self.assertEqual(encoded["labels"][-1], 99)
        self.assertTrue(all(value == -100 for value in encoded["labels"][:-5]))
        self.assertEqual(encoded["labels"][-5:], encoded["input_ids"][-5:])

    def test_comparison_rejects_different_evaluation(self):
        metrics = dict(rouge1=0.2, rouge2=0.1, rougeL=0.15, bleu=0.01)
        base = {"model": "base", "count": 10, "evaluation": {"rows": "a"}, "metrics": metrics}
        lora = {"model": "lora", "count": 10, "evaluation": {"rows": "b"}, "metrics": metrics}
        with self.assertRaises(ValueError):
            compare(base, lora)
        lora["evaluation"] = base["evaluation"]
        self.assertEqual(len(compare(base, lora)), 4)


if __name__ == "__main__":
    unittest.main()
