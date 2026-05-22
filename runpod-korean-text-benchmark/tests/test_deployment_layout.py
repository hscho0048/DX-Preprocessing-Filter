from pathlib import Path
import unittest


class DeploymentLayoutTest(unittest.TestCase):
    def test_dockerfile_uses_monorepo_root_copy_paths(self):
        dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

        self.assertIn("COPY runpod-korean-text-benchmark/requirements.txt .", dockerfile)
        self.assertIn("COPY runpod-korean-text-benchmark/ .", dockerfile)
        self.assertNotIn("COPY . .", dockerfile)


if __name__ == "__main__":
    unittest.main()
