import os
from typing import Optional

from textslinger.exceptions import InvalidLanguageModelException
from textslinger.ngram import NGramLanguageModel

from bcipy.config import LM_PATH
from bcipy.language.model.adapter import LanguageModelAdapter


class NGramLanguageModelAdapter(LanguageModelAdapter):
    """Character n-gram language model using the KenLM library for querying"""

    def __init__(self,
                 lm_path: Optional[str] = None):
        """
        Initialize instance variables and load parameters
        Args:
            lm_path - location of local ngram model - loaded from parameters if None
        """

        self._load_parameters()

        ngram_params = self.parameters['ngram']
        ngram_model = ngram_params['model_file']['value']
        self.lm_path = lm_path or f"{LM_PATH}/{ngram_model}"

    def _load_model(self) -> None:
        """Load the model itself using stored parameters"""
        if not os.path.exists(self.lm_path):
            raise InvalidLanguageModelException(f"{self.lm_path} does not exist")
        model_alphabet = [symbol.lower() for symbol in self.model_symbol_set]
        try:
            self.model = NGramLanguageModel(lm_path=self.lm_path,
                                            model_alphabet=model_alphabet)
        except OSError as error:
            if "compiled to support up to" in str(error):
                raise InvalidLanguageModelException(
                    f"{error}\nReinstall KenLM with a higher max order: "
                    "MAX_ORDER=12 pip install --no-cache-dir --force-reinstall kenlm==0.3.0") from error
            raise
