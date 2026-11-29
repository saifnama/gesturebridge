"""Regression tests for model input validation and small data splits."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ml.evaluation.compare_classifiers import _test_mask
from ml.features import LETTER_DIM, resample
from ml.training.data import encode, read_archive, validation_split

REPO = Path(__file__).resolve().parents[2]


class ModelInputsTest(unittest.TestCase):
    """Exercise model data boundaries without downloads or model assets."""

    def test_training_modules_do_not_parse_cli_arguments_on_import(self) -> None:
        statement = (
            "import ml.training.train_classifiers, ml.training.train_phrase_onnx, "
            "ml.evaluation.compare_classifiers"
        )
        result = subprocess.run(
            [sys.executable, "-c", statement, "--unrelated-argument"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rejects_inconsistent_dataset_rows(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "mismatch.npz"
            np.savez(path, X=np.zeros((2, LETTER_DIM), dtype=np.float32), y=["A"])
            with self.assertRaisesRegex(ValueError, "same number of rows"):
                read_archive(path, "letters")

    def test_label_encoding_keeps_exported_class_order(self) -> None:
        vector = np.zeros(LETTER_DIM, dtype=np.float32)
        _, targets = encode([("A", vector), ("B", vector)], ["B", "A", "B"])
        np.testing.assert_array_equal(targets, [1, 0])

    def test_random_holdout_keeps_both_sets_for_two_samples(self) -> None:
        mask, source = _test_mask(np.array(["?", "?"]))
        self.assertEqual(int(mask.sum()), 1)
        self.assertIn("RANDOM", source)

    def test_rejects_published_test_split_without_training_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "no training samples"):
            _test_mask(np.array(["test", "test"]))

    def test_training_split_rejects_single_sample(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least two"):
            validation_split(1, 7)

    def test_rejects_empty_phrase(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one frame"):
            resample([])
