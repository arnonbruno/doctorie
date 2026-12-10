import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from auto_fault import AutomotiveFaultDetector, FaultDetectionConfig


class SyntheticPipelineTest(unittest.TestCase):
    def test_training_and_saved_predictions_on_synthetic_scans(self):
        config = FaultDetectionConfig(
            base_features=("engine_rpm", "calculated_load"), n_estimators=8
        )
        X = pd.DataFrame({
            "engine_rpm": list(range(700, 900, 10)) + [1000, 1050],
            "calculated_load": [20.0] * 20 + [33.0, 34.0],
        })
        y = pd.Series([False] * 20 + [True, True])
        detector = AutomotiveFaultDetector(config)
        detector.train_model(X, y)
        predicted, scores = detector.detect_faults(X)
        self.assertEqual(len(predicted), len(X))
        self.assertTrue(np.isfinite(scores).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            detector.save_model(str(path))
            restored = AutomotiveFaultDetector()
            restored.load_model(str(path))
            restored_predictions, restored_scores = restored.detect_faults(X)
        np.testing.assert_array_equal(restored_predictions, predicted)
        np.testing.assert_allclose(restored_scores, scores)


if __name__ == "__main__":
    unittest.main()
