import unittest

from src.runpod_client import build_runpod_payload, chunk_list, parse_models


class RunPodClientTest(unittest.TestCase):
    def test_parse_models_splits_comma_separated_env_value(self):
        self.assertEqual(
            parse_models("sentiment_whitepeak, spam_youtube,zero_shot_ad"),
            ["sentiment_whitepeak", "spam_youtube", "zero_shot_ad"],
        )

    def test_build_runpod_payload_keeps_batch_size_configurable(self):
        payload = build_runpod_payload(
            texts=["a", "b"],
            models=["spam_youtube"],
            batch_size=12,
            include_raw=True,
        )

        self.assertEqual(payload["input"]["batch_size"], 12)
        self.assertEqual(payload["input"]["models"], ["spam_youtube"])
        self.assertTrue(payload["input"]["include_raw"])

    def test_chunk_list_groups_csv_rows_per_request(self):
        self.assertEqual(
            list(chunk_list([1, 2, 3, 4, 5], 2)),
            [[1, 2], [3, 4], [5]],
        )


if __name__ == "__main__":
    unittest.main()

