"""Defines the language model adapter base class."""
import json
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

from bcipy.config import DEFAULT_LM_PARAMETERS_PATH
from bcipy.core.symbols import BACKSPACE_CHAR, SPACE_CHAR
from bcipy.exceptions import InvalidSymbolSetException


class LanguageModelAdapter(ABC):
    """Abstract base class for textslinger language model adapters."""

    symbol_set: Optional[List[str]] = None
    model: Any = None

    def predict_character(self, evidence: Union[str, List[str]]) -> List[Tuple]:
        """
        Using the provided data, compute the probability distribution over the entire symbol set.
        Args:
            evidence - ['H', 'E']

        Response:
            probability - a list of symbols with probability
        """

        if self.symbol_set is None:
            raise InvalidSymbolSetException(
                "symbol set must be set prior to requesting predictions.")

        assert self.model is not None, "language model does not exist!"

        context = "".join(evidence).replace(SPACE_CHAR, ' ')
        next_char_pred = self.predict_model_symbols(context)

        # Replace space with special space
        if ' ' in next_char_pred:
            next_char_pred[SPACE_CHAR] = next_char_pred.pop(' ')

        # Add backspace, but return prob 0 from the lm
        next_char_pred[BACKSPACE_CHAR] = 0.0

        return list(sorted(next_char_pred.items(),
                    key=lambda item: item[1], reverse=True))

    def predict_model_symbols(self, context: str) -> Dict[str, float]:
        """Probability of each model symbol following the context, normalized over the model symbols."""
        result = self.model.predict_characters(
            self.model_context(context),
            output_characters=self.model_symbol_set,
            **self.prediction_options())
        log_masses = {prediction.character: prediction.probability.log_retained_joint_mass
                      for prediction in result.predictions}
        masses = {symbol: math.exp(log_masses.get(symbol.lower(), -math.inf))
                  for symbol in self.model_symbol_set}
        total = sum(masses.values())
        if total == 0:
            return {symbol: 1 / len(masses) for symbol in masses}
        return {symbol: mass / total for symbol, mass in masses.items()}

    def model_context(self, context: str) -> str:
        """Text passed to the model as left context."""
        return context

    def prediction_options(self) -> dict:
        """Extra keyword arguments for the model's predict_characters call."""
        return {}

    def _load_parameters(self) -> None:
        with open(DEFAULT_LM_PARAMETERS_PATH, 'r',
                  encoding='utf8') as params_file:
            self.parameters = json.load(params_file)

    @abstractmethod
    def _load_model(self) -> None:
        """Load the model itself using stored parameters"""

    def set_symbol_set(self, symbol_set: List[str]) -> None:
        """Update the symbol set and call for the model to be loaded"""

        self.symbol_set = symbol_set

        # LM doesn't care about backspace, needs literal space
        self.model_symbol_set = [
            ' ' if ch is SPACE_CHAR else ch for ch in self.symbol_set]
        self.model_symbol_set.remove(BACKSPACE_CHAR)

        self._load_model()
