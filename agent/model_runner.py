"""Local Hugging Face model loading and one-shot structured-action generation."""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    set_seed,
)

from agent.config import GENERATION_TIMEOUT_SECONDS, OFFLOAD_DIR
from agent.utils import sha256_file, sha256_json, sha256_text


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
GEMMA_THOUGHT_RE = re.compile(
    r"<\|channel\|>thought.*?<\|channel\|>final",
    re.DOTALL | re.IGNORECASE,
)
SEARCH_ACTION_BOUNDARY_RE = re.compile(
    r"^\s*(ACTION:[ \t]*search[ \t]*\n" r"QUERY:[ \t]*(?=[^\n]*[^\s\n])[^\n]*)(?:\n)",
    re.IGNORECASE,
)


def has_complete_search_action_boundary(text: str) -> bool:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return SEARCH_ACTION_BOUNDARY_RE.search(normalized) is not None


def trim_to_complete_search_action(text: str) -> tuple[str, int]:
    """Trim only output beyond a generation-detected search boundary."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.strip().splitlines()
    if len(lines) < 2:
        return text.strip(), 0
    trimmed = "\n".join(lines[:2]).strip()
    discarded = max(0, len(normalized.strip()) - len(trimmed))
    return trimmed, discarded


class ModelLoadError(RuntimeError):
    pass


class ModelGenerationError(RuntimeError):
    pass


class CompleteSearchActionStoppingCriteria(StoppingCriteria):
    """Stop after the newline terminating a valid one-line search query."""

    def __init__(self, input_length: int, decode: Any) -> None:
        self.input_length = input_length
        self.decode = decode
        self.completed_search_action = False

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: Any,
    ) -> bool:
        generated_ids = input_ids[0, self.input_length :].detach().cpu().tolist()
        decoded = self.decode(generated_ids)
        # Thinking is disabled for configured models. Remove any closed blocks
        # without stripping terminal newlines needed to detect the boundary.
        candidate = THINK_BLOCK_RE.sub("", decoded)
        candidate = GEMMA_THOUGHT_RE.sub("", candidate)
        self.completed_search_action = has_complete_search_action_boundary(candidate)
        return self.completed_search_action


class DeadlineStoppingCriteria(StoppingCriteria):
    def __init__(self, timeout_seconds: float) -> None:
        self.deadline = time.monotonic() + timeout_seconds
        self.timed_out = False

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: Any,
    ) -> bool:
        self.timed_out = time.monotonic() >= self.deadline
        return self.timed_out


def resolve_dtype(name: str) -> torch.dtype | str:
    mapping: dict[str, torch.dtype | str] = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def static_chat_template_hash(model_spec: dict[str, Any]) -> str:
    model_path = Path(model_spec["path"]).expanduser()
    if not model_path.exists():
        return sha256_json(
            {
                "model_source": str(model_spec["path"]),
                "revision": model_spec.get("revision"),
                "loader": model_spec["loader"],
            }
        )
    if model_spec["loader"] == "hf_tokenizer":
        chat_template_path = model_path / "chat_template.jinja"
        if chat_template_path.exists():
            return sha256_file(chat_template_path)
        tokenizer_config_path = model_path / "tokenizer_config.json"
        return sha256_file(tokenizer_config_path)
    if model_spec["loader"] == "mistral_common":
        return sha256_json(
            {
                "backend": "mistral_common.ChatCompletionRequest",
                "tekken_hash": sha256_file(model_path / "tekken.json"),
            }
        )
    raise ValueError(f"Unknown loader: {model_spec['loader']}")


def preferred_generation_token_id(
    model: Any,
    tokenizer: Any,
    attribute: str,
) -> Any:
    """Prefer checkpoint generation settings, preserving multi-EOS lists."""
    generation_config = getattr(model, "generation_config", None)
    value = getattr(generation_config, attribute, None)
    if value is not None:
        return value
    return getattr(tokenizer, attribute, None)


def resolved_generation_special_tokens(model: Any, tokenizer: Any) -> dict[str, Any]:
    bos_token_id = preferred_generation_token_id(model, tokenizer, "bos_token_id")
    eos_token_id = preferred_generation_token_id(model, tokenizer, "eos_token_id")
    pad_token_id = preferred_generation_token_id(model, tokenizer, "pad_token_id")
    if pad_token_id is None:
        pad_token_id = (
            eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        )
    return {
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
    }


def model_revision(model_path: Path) -> str:
    config_path = model_path / "config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return str(
        config.get("_commit_hash") or f"local-config-{sha256_file(config_path)[:16]}"
    )


def _first_execution_device(model: torch.nn.Module) -> torch.device:
    """Place input IDs with the language token embeddings when possible."""
    try:
        embeddings = model.get_input_embeddings()
        if embeddings is not None:
            device = next(embeddings.parameters()).device
            if device.type != "meta":
                return device
    except (AttributeError, StopIteration):
        pass

    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for key, device_value in device_map.items():
            if "embed_tokens" not in str(key):
                continue
            if device_value in {"cpu", "disk"}:
                continue
            if isinstance(device_value, int):
                return torch.device(f"cuda:{device_value}")
            return torch.device(str(device_value))
        for device_value in device_map.values():
            if device_value in {"cpu", "disk"}:
                continue
            if isinstance(device_value, int):
                return torch.device(f"cuda:{device_value}")
            return torch.device(str(device_value))
    try:
        return model.device
    except AttributeError:
        return next(model.parameters()).device


def _strip_reasoning(raw_output: str) -> tuple[str, bool]:
    """Remove unrequested reasoning content without retaining it in traces."""
    cleaned = raw_output
    removed = False
    if THINK_BLOCK_RE.search(cleaned):
        cleaned = THINK_BLOCK_RE.sub("", cleaned)
        removed = True
    if GEMMA_THOUGHT_RE.search(cleaned):
        cleaned = GEMMA_THOUGHT_RE.sub("", cleaned)
        removed = True
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        return "", True
    return cleaned.strip(), removed


class LocalModelRunner:
    def __init__(self, model_spec: dict[str, Any]) -> None:
        self.spec = dict(model_spec)
        self.model_source = str(self.spec["path"])
        self.model_path = self._resolve_model_path()
        self.model: torch.nn.Module | None = None
        self.tokenizer: Any = None
        self.loader = str(self.spec["loader"])
        self.execution_device: torch.device | None = None
        self.metadata: dict[str, Any] = {}

    def _resolve_model_path(self) -> Path:
        candidate = Path(self.model_source).expanduser()
        if candidate.exists():
            return candidate.resolve()
        if candidate.is_absolute():
            raise ModelLoadError(f"Model path does not exist: {candidate}")
        try:
            from huggingface_hub import snapshot_download

            return Path(
                snapshot_download(
                    repo_id=self.model_source,
                    revision=self.spec.get("revision"),
                    local_files_only=bool(self.spec.get("local_files_only", False)),
                )
            )
        except Exception as error:
            raise ModelLoadError(
                f"Could not resolve model {self.model_source!r}: {error}"
            ) from error

    def load(self) -> None:
        try:
            if self.loader == "hf_tokenizer":
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    local_files_only=bool(self.spec.get("local_files_only", True)),
                    trust_remote_code=bool(self.spec.get("trust_remote_code", False)),
                )
            elif self.loader == "mistral_common":
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

                self.tokenizer = MistralTokenizer.from_file(
                    self.model_path / "tekken.json"
                )
            else:
                raise ModelLoadError(f"Unknown loader backend: {self.loader}")

            offload_folder = OFFLOAD_DIR / str(self.spec["name"])
            offload_folder.mkdir(parents=True, exist_ok=True)
            common_load_kwargs = {
                "dtype": resolve_dtype(str(self.spec["dtype"])),
                "device_map": self.spec.get("device_map", "auto"),
                "local_files_only": bool(self.spec.get("local_files_only", True)),
                "low_cpu_mem_usage": True,
                "offload_folder": str(offload_folder),
                "offload_state_dict": True,
                "trust_remote_code": bool(self.spec.get("trust_remote_code", False)),
            }
            if self.spec.get("max_memory"):
                common_load_kwargs["max_memory"] = dict(self.spec["max_memory"])
            if self.spec.get("quantization"):
                from transformers import BitsAndBytesConfig

                common_load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    **self.spec["quantization"]
                )
            if self.spec["model_class"] == "auto_causal_lm":
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    **common_load_kwargs,
                )
            elif self.spec["model_class"] == "mistral3":
                from transformers import Mistral3ForConditionalGeneration

                self.model = Mistral3ForConditionalGeneration.from_pretrained(
                    self.model_path,
                    **common_load_kwargs,
                )
            else:
                raise ModelLoadError(f"Unknown model class: {self.spec['model_class']}")
            self._validate_device_placement()
            self.model.eval()
            self.execution_device = _first_execution_device(self.model)
            self.metadata = self._build_metadata()
        except Exception as error:
            self.unload()
            raise ModelLoadError(f"{type(error).__name__}: {error}") from error

    def _validate_device_placement(self) -> None:
        if self.model is None or not self.spec.get("require_gpu_only", False):
            return
        device_map = getattr(self.model, "hf_device_map", None)
        if not isinstance(device_map, dict):
            raise ModelLoadError(
                "GPU-only placement was requested, but the resolved device map is unavailable"
            )
        non_gpu = sorted(
            {str(value) for value in device_map.values() if value in {"cpu", "disk"}}
        )
        if non_gpu:
            raise ModelLoadError(
                "GPU-only placement was requested, but Accelerate assigned modules to "
                + ", ".join(non_gpu)
                + ". Free both configured GPUs and retry; CPU offload is disabled "
                "for model configurations that require GPU-only placement."
            )

    def _build_metadata(self) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        if self.loader == "hf_tokenizer":
            chat_template = getattr(self.tokenizer, "chat_template", None)
            tokenizer_configuration = {
                "class": type(self.tokenizer).__name__,
                "name_or_path": str(getattr(self.tokenizer, "name_or_path", "")),
                "vocab_size": int(getattr(self.tokenizer, "vocab_size", 0)),
                "model_max_length": int(getattr(self.tokenizer, "model_max_length", 0)),
                "padding_side": str(getattr(self.tokenizer, "padding_side", "")),
                "truncation_side": str(getattr(self.tokenizer, "truncation_side", "")),
                "special_tokens_map": dict(
                    getattr(self.tokenizer, "special_tokens_map", {})
                ),
                "chat_template_kwargs": self.spec.get("chat_template_kwargs", {}),
            }
            actual_template_hash = sha256_text(str(chat_template))
            template_source = "tokenizer.chat_template"
        else:
            from importlib.metadata import version
            from mistral_common.protocol.instruct.request import (
                ChatCompletionRequest,
            )

            probe = self.tokenizer.encode_chat_completion(
                ChatCompletionRequest(
                    messages=[
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "user"},
                    ]
                )
            ).tokens
            tokenizer_configuration = {
                "class": type(self.tokenizer).__name__,
                "mistral_common_version": version("mistral-common"),
                "tekken_hash": sha256_file(self.model_path / "tekken.json"),
            }
            actual_template_hash = sha256_json(
                {
                    "backend": "mistral_common.ChatCompletionRequest",
                    "tekken_hash": tokenizer_configuration["tekken_hash"],
                    "probe_tokens": probe,
                }
            )
            template_source = "mistral_common.ChatCompletionRequest encoder"

        return {
            "model": self.spec["name"],
            "model_path": str(self.model_path),
            "model_revision": model_revision(self.model_path),
            "model_config_hash": sha256_file(self.model_path / "config.json"),
            "loader": self.loader,
            "model_class": type(self.model).__name__,
            "dtype": str(self.spec["dtype"]),
            "device_map_requested": self.spec.get("device_map", "auto"),
            "max_memory_requested": self.spec.get("max_memory"),
            "quantization_config": self.spec.get("quantization"),
            "gpu_only_required": bool(self.spec.get("require_gpu_only", False)),
            "trust_remote_code": bool(self.spec.get("trust_remote_code", False)),
            "resolved_device_map": getattr(self.model, "hf_device_map", None),
            "execution_device": str(self.execution_device),
            "tokenizer_configuration": tokenizer_configuration,
            "chat_template_source": template_source,
            "chat_template_hash": actual_template_hash,
            "static_chat_template_hash": static_chat_template_hash(self.spec),
            "effective_generation_special_tokens": resolved_generation_special_tokens(
                self.model, self.tokenizer
            ),
        }

    def _encode_messages(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self.execution_device is None:
            raise RuntimeError("Model has no execution device")
        if self.loader == "hf_tokenizer":
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **self.spec.get("chat_template_kwargs", {}),
            )
            return {
                key: value.to(self.execution_device)
                for key, value in encoded.items()
                if isinstance(value, torch.Tensor)
            }

        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        tokenized = self.tokenizer.encode_chat_completion(
            ChatCompletionRequest(messages=messages)
        )
        input_ids = torch.tensor(
            [tokenized.tokens],
            dtype=torch.long,
            device=self.execution_device,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    def _decode(self, generated_token_ids: list[int]) -> str:
        if self.loader == "hf_tokenizer":
            return self.tokenizer.decode(
                generated_token_ids,
                skip_special_tokens=True,
            )
        return self.tokenizer.decode(generated_token_ids)

    def generate_action(
        self,
        messages: list[dict[str, str]],
        generation_config: dict[str, Any],
        generation_seed: int,
        timeout_seconds: float = GENERATION_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        if self.model is None:
            raise ModelGenerationError("Model is not loaded")
        set_seed(generation_seed)
        encoded = self._encode_messages(messages)
        input_length = int(encoded["input_ids"].shape[-1])
        deadline = DeadlineStoppingCriteria(timeout_seconds)
        complete_search = CompleteSearchActionStoppingCriteria(
            input_length=input_length,
            decode=self._decode,
        )
        stopping_criteria = StoppingCriteriaList([deadline, complete_search])

        special_tokens = resolved_generation_special_tokens(self.model, self.tokenizer)
        pad_token_id = special_tokens["pad_token_id"]
        eos_token_id = special_tokens["eos_token_id"]
        generate_kwargs = dict(generation_config)
        if pad_token_id is not None:
            generate_kwargs["pad_token_id"] = pad_token_id
        if eos_token_id is not None:
            generate_kwargs["eos_token_id"] = eos_token_id

        started = time.monotonic()
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    **encoded,
                    **generate_kwargs,
                    stopping_criteria=stopping_criteria,
                )
        except Exception as error:
            raise ModelGenerationError(f"{type(error).__name__}: {error}") from error
        elapsed = time.monotonic() - started
        generated = output[0, input_length:].detach().cpu().tolist()
        decoded = self._decode(generated)
        action_output, reasoning_removed = _strip_reasoning(decoded)
        boundary_trimmed_characters = 0
        if complete_search.completed_search_action:
            action_output, boundary_trimmed_characters = trim_to_complete_search_action(
                action_output
            )
        eos_values = (
            set(eos_token_id)
            if isinstance(eos_token_id, (list, tuple, set))
            else ({eos_token_id} if eos_token_id is not None else set())
        )
        ended_with_eos = bool(generated and generated[-1] in eos_values)
        max_new_tokens = int(generate_kwargs.get("max_new_tokens", 0))
        return {
            "raw_model_output": action_output,
            "reasoning_content_omitted": reasoning_removed,
            "generation_timed_out": bool(deadline.timed_out),
            "generation_ended_with_eos": ended_with_eos,
            "generation_hit_max_new_tokens": bool(
                max_new_tokens
                and len(generated) >= max_new_tokens
                and not ended_with_eos
            ),
            "generation_stopped_on_complete_action": bool(
                complete_search.completed_search_action
            ),
            "generation_action_boundary_trimmed_characters": (
                boundary_trimmed_characters
            ),
            "generation_stopped_on_complete_json": False,
            "generation_elapsed_seconds": elapsed,
            "input_token_count": input_length,
            "generated_token_count": len(generated),
            "generation_seed": generation_seed,
        }

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self.execution_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
