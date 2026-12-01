import re
from typing import Optional

from textslinger.exceptions import InvalidLanguageModelException
from textslinger.helpers import Device, Precision

from bcipy.config import LM_PATH
from bcipy.language.model.adapter import LanguageModelAdapter

# Words capitalized in the left context when case_simple is set
SIMPLE_UPPER_WORDS = {"i": "I", "i'll": "I'll", "i've": "I've", "i'd": "I'd", "i'm": "I'm"}


class CausalLanguageModelAdapter(LanguageModelAdapter):
    """Character language model based on a pre-trained causal model."""

    def __init__(self,
                 lang_model_name: Optional[str] = None,
                 lm_path: Optional[str] = None,
                 lm_device: str = "cpu",
                 lm_left_context: str = "",
                 beam_width: Optional[int] = None,
                 fp16: bool = True,
                 mixed_case_context: bool = True,
                 case_simple: bool = True,
                 ):
        """
        Initialize instance variables and load model parameters
        Args:
            lang_model_name    - name of the Hugging Face casual language model to load
            lm_path            - load fine-tuned model from specified directory
            lm_device          - device to use for making predictions (cpu, mps, cuda, or auto)
            lm_left_context    - text to condition start of sentence on
            beam_width         - how many hypotheses to keep during the search
            fp16               - use fp16 to save memory/compute on CUDA
            mixed_case_context - use mixed case for language model left context
            case_simple        - simple fixing of left context case
        """

        self._load_parameters()

        causal_params = self.parameters['causal']

        self.beam_width = beam_width or int(
            causal_params['beam_width']['value'])

        # We optionally load the model from a local directory, but if this is not
        # specified, we load a Hugging Face model
        self.model_name = lang_model_name or causal_params['model_name']['value']

        local_model_path = lm_path or causal_params['model_path']['value']
        self.model_dir = f"{LM_PATH}/{local_model_path}" if local_model_path != "" else None

        self.lm_device = Device(lm_device)
        self.lm_left_context = lm_left_context
        self.fp16 = fp16
        self.mixed_case_context = mixed_case_context
        self.case_simple = case_simple

    def _load_model(self) -> None:
        """Load the model itself using stored parameters"""
        # Imported here so that importing BciPy does not load transformers and torch
        from textslinger.causal_subword import CausalSubwordLanguageModel

        precision = Precision.FP16 if self.fp16 and self.lm_device == Device.CUDA else Precision.FP32
        try:
            self.model = CausalSubwordLanguageModel(
                lang_model_name=self.model_name,
                lm_path=self.model_dir,
                device=self.lm_device,
                precision=precision)
        except (OSError, ValueError) as error:
            raise InvalidLanguageModelException(
                f"Unable to load {self.model_dir or self.model_name}: {error}") from error

    def model_context(self, context: str) -> str:
        """Lowercase the typed text, then optionally restore simple casing."""
        text = context.lower()
        if self.mixed_case_context and self.case_simple and text:
            text = re.sub(r"[a-z']+", lambda word: SIMPLE_UPPER_WORDS.get(word.group(), word.group()), text)
            text = text[0].upper() + text[1:]
        return self.lm_left_context + text

    def prediction_options(self) -> dict:
        """Limit the search to beam_width hypotheses."""
        from textslinger.causal_subword import ConfigPredictCharactersSubword

        return {"config": ConfigPredictCharactersSubword(max_active_hypotheses=self.beam_width)}
