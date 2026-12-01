"""Helper functions for language model use."""
import inspect
import math
from typing import Callable, Dict, List, Tuple

import numpy as np

from bcipy.core.symbols import alphabet
from bcipy.exceptions import (LanguageModelNameInUseException,
                              LanguageModelNotInstalledException)
from bcipy.language.main import LanguageModel
from bcipy.language.model.oracle import OracleLanguageModel
from bcipy.language.model.uniform import UniformLanguageModel

# pylint: disable=unused-import
# flake8: noqa

"""Only imported models will be included in language_models_by_name"""
# flake8: noqa

VALID_LANGUAGE_MODELS: Dict[str, Callable[[], LanguageModel]] = {
    "ORACLE": OracleLanguageModel,
    "UNIFORM": UniformLanguageModel
}

# Models that require the custom-lm extra: pip install bcipy[custom-lm]
CUSTOM_LANGUAGE_MODELS = ["CAUSAL", "NGRAM", "MIXTURE"]
try:
    from bcipy.language.model.causal import CausalLanguageModelAdapter
    from bcipy.language.model.mixture import MixtureLanguageModelAdapter
    from bcipy.language.model.ngram import NGramLanguageModelAdapter
    VALID_LANGUAGE_MODELS.update({
        "CAUSAL": CausalLanguageModelAdapter,
        "NGRAM": NGramLanguageModelAdapter,
        "MIXTURE": MixtureLanguageModelAdapter,
    })
except ImportError:
    pass


def language_models_by_name() -> Dict[str, Callable[[], LanguageModel]]:
    """Returns available language models indexed by name."""
    return VALID_LANGUAGE_MODELS


def register_language_model(name: str, lm_type: Callable[[], LanguageModel]) -> None:
    if name in VALID_LANGUAGE_MODELS:
        raise LanguageModelNameInUseException(
            f"{name} is already registered as {VALID_LANGUAGE_MODELS[name]}.")
    else:
        VALID_LANGUAGE_MODELS[name] = lm_type


def init_language_model(parameters: dict) -> LanguageModel:
    """
    Init Language Model configured in the parameters. If no language model is
    specified, a uniform language model is returned.

    Parameters
    ----------
        parameters : dict
            configuration details and path locations

    Returns
    -------
        instance of a LanguageModel
    """

    language_models = language_models_by_name()
    model_type = parameters.get("lang_model_type", "UNIFORM")
    if model_type in CUSTOM_LANGUAGE_MODELS and model_type not in language_models:
        raise LanguageModelNotInstalledException(
            f"The {model_type} language model requires Python 3.12+ and: pip install bcipy[custom-lm]")
    model = language_models[model_type]

    # introspect the model arguments to determine what parameters to pass.
    args = inspect.signature(model).parameters.keys()

    # select the relevant parameters into a dict.
    params = {key: parameters[key] for key in args & parameters.keys()}

    lm = model(**params)

    lm.set_symbol_set(alphabet(parameters))

    return lm


def norm_domain(priors: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Convert a list of (symbol, likelihood) values from negative log
    likelihood to the probability domain (between 0 and 1)

    Parameters:
        priors - list of (symbol, likelihood) values.
            assumes that the units are in the negative log likelihood where
            the lowest value is the most likely.
    Returns:
        list of values in the probability domain (between 0 and 1),
            where the highest value is the most likely.
    """
    return [(sym, math.exp(-prob)) for sym, prob in priors]


def with_min_prob(symbol_probs: List[Tuple[str, float]],
                  sym_prob: Tuple[str, float]) -> List[Tuple[str, float]]:
    """Returns a new list of symbol-probability pairs where the provided
    symbol has a minimum probability given in the sym_prob.

    If the provided symbol is already in the list with a greater probability,
    the list of symbol_probs will be returned unmodified.

    If the new probability is added or modified, existing values are adjusted
    equally.

    Parameters:
    -----------
        symbol_probs - list of symbol, probability pairs
        sym_prob - (symbol, min_probability) defines the minimum probability
            for the given symbol in the returned list.

    Returns:
    -------
        list of (symbol, probability) pairs such that the sum of the
        probabilities is approx. 1.0.
    """
    new_sym, new_prob = sym_prob

    # Split out symbols and probabilities into separate lists, excluding the
    # symbol to be adjusted.
    symbols = []
    probs = []
    for sym, prob in symbol_probs:
        if sym != new_sym:
            symbols.append(sym)
            probs.append(prob)
        elif prob >= new_prob:
            # symbol prob in list is larger than minimum.
            return symbol_probs

    probabilities = np.array(probs)

    # Add new symbol and its probability
    all_probs: np.ndarray = np.append(probabilities, new_prob / (1 - new_prob))
    all_symbols = symbols + [new_sym]

    normalized = all_probs / sum(all_probs)

    return list(zip(all_symbols, normalized))


def histogram(letter_prior: List[Tuple[str, float]]) -> str:
    """Given a list of letter, prob tuples, generate a histogram that can be
    output to the console.

    Parameters:
    -----------
        letter_prior - list of letter, probability pairs
    Returns:
    --------
        printable string which contains a histogram with the letter and probability as the label.
    """
    margin = "\t"
    star = '*'
    lines = []
    for letter, prob in sorted(letter_prior):
        units = int(round(prob * 100))
        lines.append(letter + ' (' + "%03.2f" % (prob) + ") :" + margin +
                     (units * star))
    return '\n'.join(lines)
