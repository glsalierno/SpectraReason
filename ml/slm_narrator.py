"""Optional SLM-based narrator for 66-head FTIR interpretation.

This module provides an **optional** local SLM narrator using `mistralai/Ministral-3-3B-Instruct-2512`
(Apache-2.0) with the 66-head leading-call verifier and deterministic fallback.

**Off by default**: Core CLI/library usage never requires `torch`, `transformers`, or any GPU.
Enable with `--narrate local-slm` CLI flag or by explicitly importing this module.

Features:
- 66-head leading-call prompt with high-confidence specific promotion
- 4-layer deterministic verifier (wavenumber, entity, status, probability grounding)
- Retry policy preserving flagged primary groups at their allowed status
- Deterministic leading-call fallback guaranteeing 100% verified output
- Optional LoRA adapter loading via CLI flag or env var (never hardcoded)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from ml.narrator_66h import (
    NARRATIVE_SCHEMA_VERSION,
    SYSTEM_PROMPT_66H,
    build_messages_66h,
    render_leading_fallback,
    verify_narrative_66h,
)

# Default model (Apache-2.0 licensed)
DEFAULT_MODEL_ID = "mistralai/Ministral-3-3B-Instruct-2512"

# Environment variable for LoRA adapter path
LORA_ADAPTER_ENV_VAR = "SPECTRAREASON_NARRATOR_LORA_PATH"


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract first JSON object from text."""
    text = (text or "").strip()
    # Remove markdown fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        text = "\n".join(lines)
    # Find first { ... } block
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    end = start
    for i, c in enumerate(text[start:], start):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if depth != 0:
        return None
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return None


class SLMNarrator:
    """Optional local SLM narrator for 66-head FTIR interpretation.
    
    Requires `torch` and `transformers` - only imported when this class is instantiated.
    """
    
    def __init__(
        self,
        model_id: str | None = None,
        lora_path: str | Path | None = None,
        device: str | None = None,
        max_new_tokens: int = 1536,
    ) -> None:
        """Initialize the SLM narrator.
        
        Args:
            model_id: HuggingFace model ID. Defaults to Ministral-3-3B.
            lora_path: Path to local LoRA adapter. Can also be set via SPECTRAREASON_NARRATOR_LORA_PATH env var.
            device: Device to run on ("cpu", "cuda", "mps"). Auto-detected if None.
            max_new_tokens: Maximum new tokens to generate.
        """
        # Import optional dependencies only when instantiated
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "SLM narrator requires torch and transformers. "
                "Install with: pip install torch transformers\n"
                "This is an optional feature - core SpectraReason does not require these."
            ) from e
        
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.max_new_tokens = max_new_tokens
        
        # Resolve LoRA path from arg or env var
        if lora_path is None:
            lora_path = os.environ.get(LORA_ADAPTER_ENV_VAR)
        self.lora_path = Path(lora_path) if lora_path else None
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        dtype = torch.float16 if device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=device if device != "cpu" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            self.model = self.model.to(device)
        
        # Load LoRA adapter if provided
        if self.lora_path is not None and self.lora_path.exists():
            try:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, str(self.lora_path))
                self._has_lora = True
            except ImportError:
                raise ImportError(
                    "LoRA adapter loading requires peft. Install with: pip install peft"
                )
        else:
            self._has_lora = False
        
        self.model.eval()
    
    def generate(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        """Generate text from chat messages.
        
        Returns:
            Tuple of (generated_text, num_tokens).
        """
        import torch
        
        # Format messages for chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode only new tokens
        input_len = inputs["input_ids"].shape[1]
        new_tokens = outputs[0, input_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        return text.strip(), len(new_tokens)
    
    def narrate(self, bundle: dict[str, Any]) -> dict[str, Any]:
        """Generate verified narrative for evidence bundle.
        
        Uses the 66-head leading-call prompt with 4-layer verifier.
        Falls back to deterministic narrative if LLM fails verification.
        """
        t0 = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        prev_out: str | None = None
        prev_viol: list[dict[str, Any]] | None = None
        
        for idx in range(2):
            msgs = build_messages_66h(bundle, prev_out, prev_viol)
            raw, n_tok = self.generate(msgs)
            parsed = _parse_json_object(raw)
            
            if parsed is None:
                ver = {
                    "passed": False,
                    "violations": [{
                        "check": "json_parse",
                        "type": "invalid_json",
                        "field": "raw",
                        "value": "",
                        "detail": "Output was not a valid JSON object.",
                    }],
                    "component_scores": {},
                }
            else:
                ver = verify_narrative_66h(bundle, parsed)
            
            attempts.append({
                "attempt": idx + 1,
                "raw_output": raw,
                "parsed": parsed,
                "passed": bool(ver["passed"]),
                "violations": ver["violations"],
                "n_tokens": int(n_tok),
            })
            
            if ver["passed"]:
                out = dict(parsed)
                out["schema_version"] = NARRATIVE_SCHEMA_VERSION
                out["narrator"] = "slm_verified_66h"
                out["model"] = self.model_id
                out["spectrum_id"] = bundle.get("spectrum_id")
                out["fallback_used"] = False
                out["has_lora"] = self._has_lora
                out["attempts"] = attempts
                out["latency_s"] = round(time.perf_counter() - t0, 2)
                return out
            
            prev_out = raw
            prev_viol = ver["violations"]
        
        # Fallback to deterministic narrative
        fb = render_leading_fallback(bundle)
        fb["model"] = self.model_id
        fb["fallback_used"] = True
        fb["has_lora"] = self._has_lora
        fb["attempts"] = attempts
        fb["latency_s"] = round(time.perf_counter() - t0, 2)
        return fb
    
    @property
    def model_label(self) -> str:
        """Human-readable model identifier."""
        base = self.model_id.split("/")[-1]
        if self._has_lora:
            return f"{base}+LoRA"
        return base


def is_slm_available() -> bool:
    """Check if SLM dependencies (torch, transformers) are available."""
    try:
        import torch
        import transformers
        return True
    except ImportError:
        return False


def create_slm_narrator(
    model_id: str | None = None,
    lora_path: str | Path | None = None,
    device: str | None = None,
) -> SLMNarrator:
    """Factory function to create an SLM narrator.
    
    This is the recommended way to instantiate the narrator, as it checks
    for dependencies and provides clear error messages.
    """
    if not is_slm_available():
        raise ImportError(
            "SLM narrator requires torch and transformers. "
            "Install with: pip install torch transformers\n"
            "This is an optional feature - core SpectraReason does not require these."
        )
    return SLMNarrator(model_id=model_id, lora_path=lora_path, device=device)


def narrate_with_fallback(
    bundle: dict[str, Any],
    narrator: SLMNarrator | None = None,
    model_id: str | None = None,
    lora_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience function for one-shot narrative generation.
    
    If narrator is None and SLM is not available, returns deterministic fallback.
    """
    if narrator is not None:
        return narrator.narrate(bundle)
    
    if is_slm_available():
        narrator = create_slm_narrator(model_id=model_id, lora_path=lora_path)
        return narrator.narrate(bundle)
    
    # Pure deterministic fallback
    fb = render_leading_fallback(bundle)
    fb["model"] = "deterministic_only"
    fb["fallback_used"] = True
    fb["has_lora"] = False
    fb["attempts"] = []
    fb["latency_s"] = 0.0
    return fb
