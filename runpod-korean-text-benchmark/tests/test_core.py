import unittest

from model_registry import MODEL_REGISTRY
from utils import (
    clamp_batch_size,
    flatten_results_for_csv,
    normalize_hf_output,
    normalize_texts,
    resolve_requested_models,
)


class CoreUtilsTest(unittest.TestCase):
    def test_normalize_texts_only_handles_nulls_and_string_conversion(self):
        self.assertEqual(
            normalize_texts([None, "  keep spaces  ", 123]),
            ["", "  keep spaces  ", "123"],
        )

    def test_clamp_batch_size_limits_values_to_configured_range(self):
        self.assertEqual(clamp_batch_size(0, max_batch_size=16), 1)
        self.assertEqual(clamp_batch_size("4", max_batch_size=16), 4)
        self.assertEqual(clamp_batch_size(99, max_batch_size=16), 16)

    def test_resolve_all_uses_default_models_and_respects_flags(self):
        selected = resolve_requested_models(
            ["all"],
            registry=MODEL_REGISTRY,
            load_xdac=False,
            load_qwen=False,
        )

        self.assertIn("sentiment_whitepeak", selected)
        self.assertIn("zero_shot_ad", selected)
        self.assertNotIn("xdac", selected)
        self.assertNotIn("sentiment_qwen3", selected)

    def test_resolve_requested_models_rejects_unknown_name(self):
        with self.assertRaises(ValueError):
            resolve_requested_models(
                ["sentiment_whitepeak", "missing_model"],
                registry=MODEL_REGISTRY,
                load_xdac=True,
                load_qwen=False,
            )

    def test_normalize_hf_output_handles_pipeline_dict_and_list_outputs(self):
        self.assertEqual(
            normalize_hf_output({"label": "spam", "score": 0.75}),
            {"label": "spam", "score": 0.75, "raw": {"label": "spam", "score": 0.75}},
        )

        self.assertEqual(
            normalize_hf_output([{"label": "negative", "score": 0.9}]),
            {
                "label": "negative",
                "score": 0.9,
                "raw": [{"label": "negative", "score": 0.9}],
            },
        )

    def test_flatten_results_for_csv_keeps_original_columns_and_model_outputs(self):
        benchmark_result = {
            "results": [
                {
                    "index": 0,
                    "text": "raw text",
                    "outputs": {
                        "spam_sms": {"label": "spam", "score": 0.75},
                        "zero_shot_ad": {
                            "top_label": "advertisement",
                            "top_score": 0.8,
                            "labels": ["advertisement", "normal"],
                        },
                    },
                }
            ]
        }

        rows = flatten_results_for_csv(
            benchmark_result,
            original_rows=[{"doc_id": "001", "source": "blog"}],
        )

        self.assertEqual(rows[0]["doc_id"], "001")
        self.assertEqual(rows[0]["source"], "blog")
        self.assertEqual(rows[0]["benchmark_index"], 0)
        self.assertEqual(rows[0]["spam_sms_label"], "spam")
        self.assertEqual(rows[0]["spam_sms_score"], 0.75)
        self.assertEqual(rows[0]["zero_shot_ad_top_label"], "advertisement")
        self.assertEqual(rows[0]["zero_shot_ad_labels"], '["advertisement", "normal"]')


if __name__ == "__main__":
    unittest.main()
