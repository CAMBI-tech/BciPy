"""Tests for loading pickled signal models"""
import unittest
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from bcipy.signal.model import PcaRdaKdeModel
from bcipy.signal.model.serialization import load_pickle

# Saved by BciPy 2.0.1 (scikit-learn 1.2.2)
MODEL_2_0_1 = Path(__file__).parent / "integration_test_expected_output" / "fusion" / "model_eeg_0.9188.pkl"

# Class probabilities for the first 3 trials of the data below, computed with BciPy 2.0.1
EXPECTED_2_0_1 = [[-0.127635, -2.121717], [-0.12973, -2.106465], [-0.11269, -2.238928]]


class TestLoadPickle(unittest.TestCase):

    def test_load_model_saved_with_older_scikit_learn(self):
        """A model saved with an older scikit-learn loads and makes the same predictions."""
        with open(MODEL_2_0_1, "rb") as file, warnings.catch_warnings():
            # Loading a model saved with an older scikit-learn is what this test checks
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            model = load_pickle(file)
        self.assertIsInstance(model, PcaRdaKdeModel)

        pca = model.model.pipeline[0]
        data = np.random.default_rng(0).normal(size=(pca.num_ch, 50, pca.list_pca[0].n_features_in_))
        probs = model.compute_class_probabilities(data)
        np.testing.assert_allclose(probs[:3], EXPECTED_2_0_1, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
