"""Load pickled signal models, including models saved with older scikit-learn versions."""
import pickle
from typing import Any, BinaryIO

DIST_METRICS_MODULE = "sklearn.metrics._dist_metrics"


class SignalModelUnpickler(pickle.Unpickler):
    """Unpickler that maps renamed scikit-learn classes to their current names.

    scikit-learn 1.3 added a 64 suffix to its distance metric classes (e.g. EuclideanDistance64),
    which are stored in kernel density estimates.
    """

    def find_class(self, module: str, name: str) -> Any:
        """Return the class for a pickled module and name, using its current scikit-learn name."""
        if module == DIST_METRICS_MODULE:
            from sklearn.metrics import _dist_metrics
            if not hasattr(_dist_metrics, name) and hasattr(_dist_metrics, f"{name}64"):
                name = f"{name}64"
        return super().find_class(module, name)


def load_pickle(file: BinaryIO) -> Any:
    """Unpickle a signal model from an open binary file.

    Reading pickled files is a potential security risk. Only load from trusted sources.
    """
    return SignalModelUnpickler(file).load()
