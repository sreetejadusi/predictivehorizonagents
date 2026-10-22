"""Token counting and accounting utilities for supervisory interventions.

This module provides token-level measurement infrastructure for Phase 7.13:
1. Exact Byte-Pair Encoding (BPE) tokenization matching the target Qwen2/Qwen2.5 tokenizer
   (vocab size 151,643) without external heavy dependencies.
2. Separation of nominal template estimates (Phase 7.1 Table 5) from tokenizer-measured counts.
3. Accounting for injected tokens, ordinary model tokens, and cumulative context persistence.
4. Robust handling of unavailable runtime telemetry or missing tokenizer files.
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    ACT_1_PROMPT,
    ACT_2_PROMPT,
    ACT_3_PROMPT_DEFAULT,
    ACT_3_PROMPT_TEMPLATE,
    ACT_4_PROMPT,
    ACTION_TOKEN_ESTIMATES,
    ALL_ACTIONS,
)

# Standard template identifiers and text mappings
INTERVENTION_TEMPLATES: Dict[str, str] = {
    ACT_0: "",
    ACT_1: ACT_1_PROMPT,
    ACT_2: ACT_2_PROMPT,
    ACT_3: ACT_3_PROMPT_DEFAULT,
    ACT_4: ACT_4_PROMPT,
    ACT_5: "",
}


def _bytes_to_unicode() -> Dict[int, str]:
    """Returns mapping from byte integers (0..255) to visible unicode characters.

    Matches HuggingFace tokenizers ByteLevel pre-tokenizer mapping.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class QwenBpeTokenizer:
    """Zero-dependency Byte-Pair Encoding tokenizer for Qwen2/Qwen2.5 vocabularies.

    Reads standard tokenizer.json containing the 151,643 vocabulary and merges.
    """

    DEFAULT_CACHE_PATHS = [
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/545dc4251c05440727734bcd94334791f6ab0192/tokenizer.json"
        ),
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/tokenizer.json"
        ),
    ]

    def __init__(self, tokenizer_path: Optional[str] = None):
        self.tokenizer_path = tokenizer_path or self._find_available_path()
        self.is_loaded = False
        self.vocab: Dict[str, int] = {}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        self.byte_encoder = _bytes_to_unicode()
        self.pat = re.compile(
            r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[\w]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        )
        self.metadata: Dict[str, Any] = {
            "tokenizer_class": "Qwen2Tokenizer",
            "target_model": "Qwen/Qwen2.5-7B-Instruct",
            "vocab_size": 0,
            "merges_count": 0,
            "path": self.tokenizer_path,
            "loaded": False,
        }

        if self.tokenizer_path and os.path.exists(self.tokenizer_path):
            self._load_from_path(self.tokenizer_path)

    def _find_available_path(self) -> Optional[str]:
        for p in self.DEFAULT_CACHE_PATHS:
            if os.path.exists(p):
                return p
        return None

    def _load_from_path(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.vocab = data.get("model", {}).get("vocab", {})
            merges = data.get("model", {}).get("merges", [])
            # Merges are stored as pairs of strings e.g. ["Ġ", "Ġ"]
            self.bpe_ranks = {
                (tuple(m) if isinstance(m, list) else tuple(m.split())): i
                for i, m in enumerate(merges)
            }
            self.is_loaded = True
            self.metadata["vocab_size"] = len(self.vocab)
            self.metadata["merges_count"] = len(self.bpe_ranks)
            self.metadata["loaded"] = True
        except Exception as e:
            self.is_loaded = False
            self.metadata["load_error"] = str(e)

    def is_available(self) -> bool:
        return self.is_loaded

    def _bpe(self, token: str) -> List[str]:
        word = tuple(token)
        pairs = set(zip(word[:-1], word[1:]))
        if not pairs:
            return [token]
        while True:
            min_pair = min(
                pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf"))
            )
            if min_pair not in self.bpe_ranks:
                break
            first, second = min_pair
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = set(zip(word[:-1], word[1:]))
        return list(word)

    def tokenize(self, text: str) -> List[str]:
        """Encodes text into a list of BPE subword tokens."""
        if not text:
            return []
        if not self.is_loaded:
            raise RuntimeError(
                "QwenBpeTokenizer is not loaded. Tokenizer path unavailable."
            )

        tokens = []
        for match in self.pat.finditer(text):
            chunk = match.group(0)
            byte_chunk = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            sub_tokens = self._bpe(byte_chunk)
            tokens.extend(sub_tokens)
        return tokens

    def count_tokens(self, text: str) -> Optional[int]:
        """Returns exact token count, or None if tokenizer is unavailable."""
        if not text:
            return 0
        if not self.is_loaded:
            return None
        return len(self.tokenize(text))


# Singleton tokenizer instance
_DEFAULT_TOKENIZER: Optional[QwenBpeTokenizer] = None


def get_default_tokenizer() -> QwenBpeTokenizer:
    global _DEFAULT_TOKENIZER
    if _DEFAULT_TOKENIZER is None:
        _DEFAULT_TOKENIZER = QwenBpeTokenizer()
    return _DEFAULT_TOKENIZER


def get_template_sha256(text: str) -> str:
    """Computes SHA-256 hash of a prompt string for stable tracking."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit_intervention_templates(
    tokenizer: Optional[QwenBpeTokenizer] = None,
) -> Dict[str, Dict[str, Any]]:
    """Generates an audit of all standard intervention templates.

    Reports characters, words, nominal estimates, measured BPE tokens, and hashes.
    """
    tok = tokenizer or get_default_tokenizer()
    audit: Dict[str, Dict[str, Any]] = {}

    for action_id in ALL_ACTIONS:
        text = INTERVENTION_TEMPLATES.get(action_id, "")
        nominal = ACTION_TOKEN_ESTIMATES.get(action_id, 0)
        char_count = len(text)
        word_count = len(text.split()) if text else 0
        sha256 = get_template_sha256(text) if text else "N/A_EMPTY"

        bpe_tokens = tok.count_tokens(text) if tok.is_available() else None
        measured_status = (
            "EXACT_BPE_MEASURED" if bpe_tokens is not None else "UNAVAILABLE_NO_TOKENIZER"
        )

        audit[action_id] = {
            "action_id": action_id,
            "nominal_token_estimate": nominal,
            "measured_bpe_tokens": bpe_tokens,
            "measured_status": measured_status,
            "discrepancy_nominal_minus_measured": (
                (nominal - bpe_tokens) if bpe_tokens is not None else None
            ),
            "ratio_nominal_to_measured": (
                round(nominal / bpe_tokens, 2)
                if (bpe_tokens is not None and bpe_tokens > 0)
                else (1.0 if nominal == 0 and bpe_tokens == 0 else None)
            ),
            "character_count": char_count,
            "word_count": word_count,
            "sha256_hash": sha256,
            "raw_text_repr": repr(text),
        }

    # Add dynamic template audit for ACT_3 with parameters
    sample_missing = '["output.txt"]'
    dynamic_act3_text = ACT_3_PROMPT_TEMPLATE.format(missing_files=sample_missing)
    bpe_dyn = tok.count_tokens(dynamic_act3_text) if tok.is_available() else None
    audit["ACT_3_DYNAMIC_SAMPLE"] = {
        "action_id": "ACT_3_DYNAMIC_SAMPLE",
        "sample_parameter": sample_missing,
        "nominal_token_estimate": ACTION_TOKEN_ESTIMATES[ACT_3],
        "measured_bpe_tokens": bpe_dyn,
        "measured_status": (
            "EXACT_BPE_MEASURED" if bpe_dyn is not None else "UNAVAILABLE_NO_TOKENIZER"
        ),
        "discrepancy_nominal_minus_measured": (
            (ACTION_TOKEN_ESTIMATES[ACT_3] - bpe_dyn) if bpe_dyn is not None else None
        ),
        "ratio_nominal_to_measured": (
            round(ACTION_TOKEN_ESTIMATES[ACT_3] / bpe_dyn, 2)
            if (bpe_dyn is not None and bpe_dyn > 0)
            else None
        ),
        "character_count": len(dynamic_act3_text),
        "word_count": len(dynamic_act3_text.split()),
        "sha256_hash": get_template_sha256(dynamic_act3_text),
        "raw_text_repr": repr(dynamic_act3_text),
    }

    return audit


def extract_trajectory_token_accounting(
    trajectory_data: Dict[str, Any],
    tokenizer: Optional[QwenBpeTokenizer] = None,
    live_inference_available: bool = False,
) -> Dict[str, Any]:
    """Extracts granular token accounting from a trajectory record.

    Separates:
    - Nominal injected prompt tokens (Phase 7.1 Table 5)
    - Measured BPE injected prompt tokens (via Qwen2Tokenizer)
    - Ordinary model input/output tokens (or marked UNAVAILABLE)
    - Context persistence accumulation across multi-turn history
    - Double-counting prevention: explicitly differentiates additive vs partitioned tokens
    """
    tok = tokenizer or get_default_tokenizer()
    steps = trajectory_data.get("steps", [])
    total_steps = len(steps)

    injected_nominal_sum = 0
    injected_measured_sum = 0
    has_measured_tokenizer = tok.is_available()

    injected_records = []
    cumulative_persistence_nominal = 0
    cumulative_persistence_measured = 0

    for step_idx, s in enumerate(steps):
        step_num = s.get("step_number", step_idx + 1)
        interv = s.get("intervention") or {}
        action_id = interv.get("action_id", ACT_0)

        if action_id != ACT_0:
            nominal_tok = interv.get("injected_tokens", ACTION_TOKEN_ESTIMATES.get(action_id, 0))
            injected_nominal_sum += nominal_tok

            # Compute exact BPE tokens for this specific step's prompt
            raw_prompt = ""
            if action_id == ACT_1:
                raw_prompt = ACT_1_PROMPT
            elif action_id == ACT_2:
                raw_prompt = ACT_2_PROMPT
            elif action_id == ACT_3:
                raw_prompt = interv.get("synthetic_observation") or ACT_3_PROMPT_DEFAULT
            elif action_id == ACT_4:
                raw_prompt = ACT_4_PROMPT

            exact_tok = tok.count_tokens(raw_prompt) if has_measured_tokenizer else None
            if exact_tok is not None:
                injected_measured_sum += exact_tok

            # Multi-turn context persistence: if text persists in conversation history,
            # it is re-ingested as input tokens on all subsequent turns (T - step_num + 1)
            remaining_turns = max(1, total_steps - step_num + 1)
            cumulative_persistence_nominal += nominal_tok * remaining_turns
            if exact_tok is not None:
                cumulative_persistence_measured += exact_tok * remaining_turns

            injected_records.append({
                "step": step_num,
                "action_id": action_id,
                "nominal_tokens": nominal_tok,
                "measured_bpe_tokens": exact_tok,
                "remaining_turns_affected": remaining_turns,
                "persistence_nominal_tokens": nominal_tok * remaining_turns,
                "persistence_measured_tokens": (
                    (exact_tok * remaining_turns) if exact_tok is not None else None
                ),
            })

    # Ordinary model tokens from runtime telemetry
    meta_tokens = trajectory_data.get("metadata", {}).get("total_tokens") or {}
    if live_inference_available and meta_tokens.get("total", 0) > 0:
        model_input_tokens = meta_tokens.get("input", 0)
        model_output_tokens = meta_tokens.get("output", 0)
        model_total_tokens = meta_tokens.get("total", 0)
        model_token_status = "RECORDED_LIVE_TELEMETRY"
    else:
        # Strict scientific integrity: do not fabricate model tokens from step counts or mock loops
        model_input_tokens = "UNAVAILABLE_MODEL_RUNTIME_BLOCKED"
        model_output_tokens = "UNAVAILABLE_MODEL_RUNTIME_BLOCKED"
        model_total_tokens = "UNAVAILABLE_MODEL_RUNTIME_BLOCKED"
        model_token_status = "UNAVAILABLE_MODEL_RUNTIME_BLOCKED"

    return {
        "trajectory_id": trajectory_data.get("metadata", {}).get("trajectory_id", "unknown"),
        "total_steps": total_steps,
        "interventions_count": len(injected_records),
        "injected_records": injected_records,
        "injected_tokens": {
            "nominal_total": injected_nominal_sum,
            "measured_bpe_total": injected_measured_sum if has_measured_tokenizer else None,
            "measured_status": "EXACT_BPE_MEASURED" if has_measured_tokenizer else "UNAVAILABLE_NO_TOKENIZER",
            "tokenizer_metadata": tok.metadata,
        },
        "context_persistence_projection": {
            "cumulative_nominal_context_tokens": cumulative_persistence_nominal,
            "cumulative_measured_context_tokens": (
                cumulative_persistence_measured if has_measured_tokenizer else None
            ),
            "persistence_model": "concatenated_multi_turn_history",
        },
        "ordinary_model_tokens": {
            "input_tokens": model_input_tokens,
            "output_tokens": model_output_tokens,
            "total_tokens": model_total_tokens,
            "status": model_token_status,
            "accounting_note": (
                "When live foundation-model inference is active, injected prompt tokens are "
                "included within the observation string received by the model and therefore form "
                "a subset of model_input_tokens. They must NOT be double-counted as an external additive burden."
            ),
        },
    }
