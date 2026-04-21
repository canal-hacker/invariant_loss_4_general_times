from __future__ import annotations

from dataclasses import dataclass
import logging

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


LOGGER = logging.getLogger("scan-baseline")
BENIGN_TIED_WEIGHT_MISSING_KEYS = {
    "encoder.embed_tokens.weight",
    "decoder.embed_tokens.weight",
    "lm_head.weight",
}


@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase


def load_model_and_tokenizer(
    model_name_or_path: str,
    output_hidden_states: bool = False,
    output_attentions: bool = False,
) -> ModelBundle:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model, loading_info = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path,
            output_loading_info=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load model/tokenizer from {model_name_or_path!r}. "
            "Check the checkpoint path or Hugging Face model name in the config."
        ) from exc

    _log_loading_info(model_name_or_path=model_name_or_path, loading_info=loading_info)

    model.config.output_hidden_states = output_hidden_states
    model.config.output_attentions = output_attentions
    model.config.return_dict = True

    if model.config.decoder_start_token_id is None:
        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id or the model must define decoder_start_token_id.")
        model.config.decoder_start_token_id = tokenizer.pad_token_id

    return ModelBundle(model=model, tokenizer=tokenizer)


def _log_loading_info(model_name_or_path: str, loading_info: dict[str, object]) -> None:
    missing_keys = set(loading_info.get("missing_keys", []))
    unexpected_keys = set(loading_info.get("unexpected_keys", []))
    mismatched_keys = set(loading_info.get("mismatched_keys", []))
    error_messages = list(loading_info.get("error_msgs", []))

    if not missing_keys and not unexpected_keys and not mismatched_keys and not error_messages:
        LOGGER.info("Model reload check passed cleanly for %s", model_name_or_path)
        return

    if missing_keys and missing_keys.issubset(BENIGN_TIED_WEIGHT_MISSING_KEYS):
        LOGGER.info(
            "Model reload for %s reported only tied-weight aliases as missing (%s); this is benign for T5-style checkpoints.",
            model_name_or_path,
            sorted(missing_keys),
        )
        missing_keys = set()

    if missing_keys or unexpected_keys or mismatched_keys or error_messages:
        LOGGER.warning(
            "Model reload diagnostics for %s | missing=%s | unexpected=%s | mismatched=%s | errors=%s",
            model_name_or_path,
            sorted(missing_keys),
            sorted(unexpected_keys),
            sorted(mismatched_keys),
            error_messages,
        )
