from math import isclose
from typing import Any, Dict, List, Optional

from textslinger.exceptions import InvalidLanguageModelException

from bcipy.config import LM_PATH
from bcipy.language.model.adapter import LanguageModelAdapter
from bcipy.language.model.causal import CausalLanguageModelAdapter
from bcipy.language.model.ngram import NGramLanguageModelAdapter


class UniformComponent:
    """Uniform distribution over the model symbols, for use in a mixture."""

    def __init__(self) -> None:
        self.model_symbol_set: List[str] = []

    def set_model_symbol_set(self, model_symbol_set: List[str]) -> None:
        """Set the symbols to predict."""
        self.model_symbol_set = model_symbol_set

    def predict_model_symbols(self, context: str) -> Dict[str, float]:
        """Equal probability for every symbol."""
        return {symbol: 1 / len(self.model_symbol_set) for symbol in self.model_symbol_set}


class MixtureLanguageModelAdapter(LanguageModelAdapter):
    """Character language model that mixes any combination of other models."""

    supported_lm_types = ["CAUSAL", "NGRAM", "UNIFORM"]

    @staticmethod
    def validate_parameters(types: Optional[List[str]],
                            weights: Optional[List[float]],
                            params: Optional[List[Dict[str, str]]]) -> None:
        """Raise InvalidLanguageModelException if the mixture parameters are inconsistent."""
        if params is not None and (types is None or len(types) != len(params)):
            raise InvalidLanguageModelException("Length of parameters does not match length of types")
        if weights is not None:
            if types is None or len(types) != len(weights):
                raise InvalidLanguageModelException("Length of weights does not match length of types")
            if not isclose(sum(weights), 1.0, abs_tol=1e-05):
                raise InvalidLanguageModelException("Weights do not sum to 1")
        if types is not None:
            if weights is None:
                raise InvalidLanguageModelException("Model weights not provided")
            if params is None:
                raise InvalidLanguageModelException("Model parameters not provided")
            if not all(x in MixtureLanguageModelAdapter.supported_lm_types for x in types):
                raise InvalidLanguageModelException(
                    f"Supported model types: {MixtureLanguageModelAdapter.supported_lm_types}")

    def __init__(self,
                 lm_types: Optional[List[str]] = None,
                 lm_weights: Optional[List[float]] = None,
                 lm_params: Optional[List[Dict[str, str]]] = None):
        """
        Initialize instance variables and load parameters
        Args:
            lm_types - list of types of models to mix
            lm_weights - list of weights to use when mixing the models
            lm_params - list of dictionaries to pass as parameters for each model's instantiation
        """

        self.validate_parameters(lm_types, lm_weights, lm_params)

        self._load_parameters()

        mixture_params = self.parameters['mixture']
        self.lm_types = lm_types or mixture_params['model_types']['value']
        self.lm_weights = lm_weights or mixture_params['model_weights']['value']
        self.lm_params = lm_params or mixture_params['model_params']['value']

        for type, params in zip(self.lm_types, self.lm_params):
            if type == "NGRAM":
                params["lm_path"] = f"{LM_PATH}/{params['lm_path']}"

        self.validate_parameters(self.lm_types, self.lm_weights, self.lm_params)

    def _load_model(self) -> None:
        """Load the component models"""
        assert self.symbol_set is not None, "symbol set must be set before loading the models"
        components: List[Any] = []
        for lm_type, params in zip(self.lm_types, self.lm_params):
            if lm_type == "UNIFORM":
                uniform = UniformComponent()
                uniform.set_model_symbol_set(self.model_symbol_set)
                components.append(uniform)
                continue
            adapter_type = NGramLanguageModelAdapter if lm_type == "NGRAM" else CausalLanguageModelAdapter
            try:
                adapter = adapter_type(**params)
                adapter.set_symbol_set(self.symbol_set)
            except InvalidLanguageModelException as error:
                raise InvalidLanguageModelException(
                    f"Error in creation of model type {lm_type}: {error}") from error
            components.append(adapter)
        self.model = components

    def predict_model_symbols(self, context: str) -> Dict[str, float]:
        """Weighted sum of each component model's predictions."""
        mixed = {symbol: 0.0 for symbol in self.model_symbol_set}
        for component, weight in zip(self.model, self.lm_weights):
            for symbol, prob in component.predict_model_symbols(context).items():
                mixed[symbol] += weight * prob
        return mixed
