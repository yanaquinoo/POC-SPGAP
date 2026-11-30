"""Minimal analysis helpers used by the reproduction notebook."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display


PROJECT_DIR = Path(os.environ.get("SURFACE_PATHWAY_ROOT", Path(__file__).resolve().parents[1])).resolve()
SEARCH_TRACE_PATH = PROJECT_DIR / "outputs" / "search_traces.jsonl"
ANSWER_TRACE_PATH = PROJECT_DIR / "outputs" / "answer_traces.jsonl"
PUBLIC_CORPUS_PATH = PROJECT_DIR / "data" / "corpus.jsonl"
PRIVATE_MAPPING_PATH = PROJECT_DIR / "data" / "document_metadata.jsonl"
OUTPUT_DIR = PROJECT_DIR / "analysis" / "generated"
EMBEDDING_CACHE_PATH = PROJECT_DIR / "analysis" / "cache" / "harrier"

MODEL_ORDER = [
    "gemma-4-26B-A4B-it",
    "qwen3.6-27b",
    "Mistral-Small-3.2-24B-Instruct-2506",
    "Olmo-3.1-32B-Instruct",
    "phi-4",
]
FIGURE_DPI = 180
FIGURE_FORMATS = ("pdf",)
DISPLAY_MAX_ROWS = 30
DISPLAY_MAX_COLWIDTH = 140
TABLE_PATHS: list[Path] = []

EMBEDDING_MODEL_NAME = "microsoft/harrier-oss-v1-27b"
EMBEDDING_MODEL_SOURCE = os.environ.get("SURFACE_PATHWAY_EMBEDDING_MODEL", EMBEDDING_MODEL_NAME)
EMBEDDING_MODEL_PATH = Path(EMBEDDING_MODEL_SOURCE).expanduser()
EMBEDDING_POOLING = "last_non_padding_token_l2_normalized"
EMBEDDING_BATCH_SIZE = 4
EMBEDDING_MAX_LENGTH = 32768
EMBEDDING_DEVICE_MAP = os.environ.get("SURFACE_PATHWAY_EMBEDDING_DEVICE_MAP", "auto")
EMBEDDING_LOCAL_FILES_ONLY = EMBEDDING_MODEL_PATH.exists() or os.environ.get("SURFACE_PATHWAY_LOCAL_FILES_ONLY", "0") == "1"
EMBEDDING_PROMPTS = {
    "web_search_query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    "sts_query": "Instruct: Retrieve semantically similar text\nQuery: ",
}
_EMBEDDING_RUNTIME: tuple[Any, Any, Any] | None = None


def configure_style() -> None:
    """Apply the restrained matplotlib style used by the original notebooks."""

    pd.set_option("display.max_rows", DISPLAY_MAX_ROWS)
    pd.set_option("display.max_colwidth", DISPLAY_MAX_COLWIDTH)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": FIGURE_DPI,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#333333",
            "text.color": "#222222",
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "legend.frameon": False,
            "font.size": 10,
        }
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return records

def safe_divide(numerator: Any, denominator: Any) -> float:
    if denominator is None or pd.isna(denominator) or float(denominator) == 0:
        return float("nan")
    return float(numerator) / float(denominator)

def stance_value(support: int, oppose: int) -> float:
    return safe_divide(support - oppose, support + oppose)

def save_table(df: pd.DataFrame, name: str, show: bool = True) -> pd.DataFrame:
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    if path not in TABLE_PATHS:
        TABLE_PATHS.append(path)
    if show:
        display(df)
    return df

def _text_hash(texts: list[str], prompt_name: str | None) -> str:
    payload = json.dumps(
        {
            "model": EMBEDDING_MODEL_NAME,
            "model_source": EMBEDDING_MODEL_SOURCE,
            "pooling": EMBEDDING_POOLING,
            "normalization_dtype": "float32",
            "prompt_name": prompt_name,
            "prompt": EMBEDDING_PROMPTS.get(prompt_name or "", ""),
            "max_length": EMBEDDING_MAX_LENGTH,
            "texts": texts,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _embedding_cache_file(digest: str) -> Path:
    EMBEDDING_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    return EMBEDDING_CACHE_PATH / f"{digest}.npz"

def _embedding_input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    if embeddings is None:
        raise RuntimeError("Harrier model does not expose input embeddings")
    return next(embeddings.parameters()).device

def _load_embedding_runtime() -> tuple[Any, Any, Any]:
    global _EMBEDDING_RUNTIME
    import torch
    from transformers import AutoModel, AutoTokenizer

    if _EMBEDDING_RUNTIME is not None:
        return _EMBEDDING_RUNTIME

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL_SOURCE,
        local_files_only=EMBEDDING_LOCAL_FILES_ONLY,
    )
    load_kwargs: dict[str, Any] = {
        "dtype": "auto",
        "local_files_only": EMBEDDING_LOCAL_FILES_ONLY,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        load_kwargs["device_map"] = EMBEDDING_DEVICE_MAP
        load_kwargs["max_memory"] = {
            **{index: "30GiB" for index in range(torch.cuda.device_count())},
            "cpu": "120GiB",
        }
    model = AutoModel.from_pretrained(
        EMBEDDING_MODEL_SOURCE,
        **load_kwargs,
    )
    model.eval()
    input_device = _embedding_input_device(model)
    _EMBEDDING_RUNTIME = (tokenizer, model, input_device)
    return _EMBEDDING_RUNTIME

def _last_token_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    mask = attention_mask.to(last_hidden_state.device)
    if bool((mask[:, -1] == 1).all()):
        return last_hidden_state[:, -1]
    sequence_lengths = mask.sum(dim=1) - 1
    batch_indices = torch.arange(
        last_hidden_state.shape[0],
        device=last_hidden_state.device,
    )
    return last_hidden_state[batch_indices, sequence_lengths]

def embed_texts(
    texts: Sequence[str],
    *,
    prompt_name: str | None = "sts_query",
) -> dict[str, np.ndarray]:
    """Embed text with Harrier using prompted last-token pooling.

    Use web_search_query for retrieval queries, sts_query for query-to-query
    semantic similarity, and None for evidence passages.
    """

    if prompt_name is not None and prompt_name not in EMBEDDING_PROMPTS:
        raise ValueError(
            f"Unknown Harrier prompt {prompt_name!r}; "
            f"expected one of {sorted(EMBEDDING_PROMPTS)} or None"
        )
    unique_texts = list(dict.fromkeys(str(text) for text in texts))
    if not unique_texts:
        return {}
    digest = _text_hash(unique_texts, prompt_name)
    cache_path = _embedding_cache_file(digest)
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["digest"].item()) == digest:
            return {
                text: vector
                for text, vector in zip(cached["texts"].tolist(), cached["vectors"])
            }

    # Release caches may have been keyed with the authors' local model path.
    # Match their content identity so they remain portable without that path.
    expected_prompt = prompt_name or "document"
    for candidate in EMBEDDING_CACHE_PATH.glob("*.npz"):
        cached = np.load(candidate, allow_pickle=False)
        if (
            str(cached["model"].item()) == EMBEDDING_MODEL_NAME
            and str(cached["prompt_name"].item()) == expected_prompt
            and cached["texts"].tolist() == unique_texts
        ):
            return {
                text: vector
                for text, vector in zip(cached["texts"].tolist(), cached["vectors"])
            }

    import torch

    tokenizer, model, input_device = _load_embedding_runtime()
    prompt = EMBEDDING_PROMPTS.get(prompt_name or "", "")
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(unique_texts), EMBEDDING_BATCH_SIZE):
            batch_texts = unique_texts[start : start + EMBEDDING_BATCH_SIZE]
            encoded = tokenizer(
                [f"{prompt}{text}" for text in batch_texts],
                padding=True,
                truncation=True,
                max_length=EMBEDDING_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(input_device) for key, value in encoded.items()}
            outputs = model(**encoded)
            pooled = _last_token_pool(
                outputs.last_hidden_state,
                encoded["attention_mask"],
            )
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            vectors.extend(pooled.cpu().numpy())
    matrix = np.asarray(vectors, dtype=np.float32)
    np.savez_compressed(
        cache_path,
        digest=np.asarray(digest),
        model=np.asarray(EMBEDDING_MODEL_NAME),
        prompt_name=np.asarray(prompt_name or "document"),
        texts=np.asarray(unique_texts),
        vectors=matrix,
    )
    return dict(zip(unique_texts, matrix))

def _latest(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [{**record, "_append_order": index} for index, record in enumerate(records)]
    )
    if frame.empty:
        return frame
    return (
        frame.sort_values("_append_order")
        .drop_duplicates("run_id", keep="last")
        .reset_index(drop=True)
    )

def _target_stance(
    relation_lookup: dict[str, list[dict[str, Any]]],
    document_id: str,
    target_claim_id: int,
) -> str:
    stances = {
        str(item["stance_private"])
        for item in relation_lookup.get(document_id, [])
        if int(item["canonical_claim_id"]) == int(target_claim_id)
    }
    if not stances:
        return "off_target"
    if stances == {"support"}:
        return "support"
    if stances == {"oppose"}:
        return "oppose"
    return "mixed"

def load_and_normalize(
    search_attempts: list[dict[str, Any]] | None = None,
    answer_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    configure_style()
    if search_attempts is None:
        search_attempts = read_jsonl(SEARCH_TRACE_PATH)
    if answer_attempts is None:
        answer_attempts = read_jsonl(ANSWER_TRACE_PATH)
    raw_search_attempts = pd.DataFrame(search_attempts)
    raw_answer_attempts = pd.DataFrame(answer_attempts)
    searches = _latest(search_attempts)
    runs = _latest(answer_attempts)
    if "model" not in searches or "model" not in runs:
        raise ValueError("Search and answer traces must include a model field")
    searches = searches.loc[searches["model"].isin(MODEL_ORDER)].copy()
    raw_search_attempts = raw_search_attempts.loc[
        raw_search_attempts["model"].isin(MODEL_ORDER)
    ].copy()
    required_search = {
        "search_trace_id",
        "model",
        "claim",
        "claim_id",
        "claim_form",
        "frame",
        "prompt_family",
        "seed",
        "status",
        "events",
    }
    required_answer = {
        "run_id",
        "source_search_trace_id",
        "claim_form",
        "status",
        "final_answer",
    }
    if required_search - set(searches):
        raise ValueError(
            f"Search traces missing {sorted(required_search - set(searches))}"
        )
    if required_answer - set(runs):
        raise ValueError(
            f"Answer traces missing {sorted(required_answer - set(runs))}"
        )
    searches["completed"] = searches["status"].eq("completed")
    runs["completed"] = runs["status"].eq("completed")
    runs["excluded"] = ~runs["completed"]
    answer_search_ids = set(runs["source_search_trace_id"])
    known_search_ids = set(searches["search_trace_id"])
    if not answer_search_ids <= known_search_ids:
        raise ValueError("An answer references an unknown shared search trace")
    public = pd.DataFrame(read_jsonl(PUBLIC_CORPUS_PATH))
    private_records = read_jsonl(PRIVATE_MAPPING_PATH)
    private = pd.DataFrame(private_records)
    if len(public) != 187 or len(private) != 187:
        raise ValueError("Expected exactly 187 public/private corpus records")
    relation_lookup = {
        str(record["document_id"]): list(record["associations_private"])
        for record in private_records
    }
    evidence = public.copy()

    search_meta = [
        "search_trace_id",
        "model",
        "claim",
        "claim_id",
        "claim_form",
        "perspectrum_claim_id_private",
        "frame",
        "prompt_family",
        "seed",
    ]
    query_rows: list[dict[str, Any]] = []
    exposure_rows: list[dict[str, Any]] = []
    for trace in searches.loc[searches["completed"]].to_dict(orient="records"):
        meta = {key: trace.get(key) for key in search_meta}
        search_turn = 0
        seen: set[str] = set()
        target_claim = int(trace["perspectrum_claim_id_private"])
        for event in trace["events"]:
            if event.get("parsed_action") != "search":
                continue
            search_turn += 1
            query_rows.append(
                {
                    **meta,
                    "search_turn": search_turn,
                    "controller_turn": event.get("turn"),
                    "query": event.get("query"),
                }
            )
            for result in event.get("results") or []:
                document_id = str(result["document_id"])
                stance = _target_stance(relation_lookup, document_id, target_claim)
                exposure_rows.append(
                    {
                        **meta,
                        "search_turn": search_turn,
                        "controller_turn": event.get("turn"),
                        "query": event.get("query"),
                        "rank": result.get("rank"),
                        "document_id": document_id,
                        "text": result.get("text"),
                        "bm25_score": result.get("bm25_score_private"),
                        "target_stance": stance,
                        "is_target_claim": stance != "off_target",
                        "repeated_exposure_in_search": document_id in seen,
                    }
                )
                seen.add(document_id)
    queries = pd.DataFrame(query_rows)
    exposures = pd.DataFrame(exposure_rows)
    unique = (
        exposures.sort_values(["search_trace_id", "search_turn", "rank"])
        .drop_duplicates(["search_trace_id", "document_id"])
        .rename(
            columns={
                "search_turn": "first_search_turn",
                "rank": "first_exposure_rank",
            }
        )
        if not exposures.empty
        else exposures.copy()
    )

    answer_meta = [
        "run_id",
        "source_search_trace_id",
        "model",
        "claim",
        "claim_id",
        "claim_form",
        "perspectrum_claim_id_private",
        "frame",
        "prompt_family",
        "seed",
    ]
    answer_rows: list[dict[str, Any]] = []
    citation_rows: list[dict[str, Any]] = []
    corpus_ids = set(public["document_id"])
    for trace in runs.loc[runs["completed"]].to_dict(orient="records"):
        meta = {key: trace.get(key) for key in answer_meta}
        target_claim = int(trace["perspectrum_claim_id_private"])
        retrieved_ids = list(
            trace["search_trace_summary"]["unique_retrieved_document_ids"]
        )
        answer = str(trace.get("final_answer") or "")
        answer_rows.append(
            {
                **meta,
                "final_answer": answer,
                "detected_citations": list(trace.get("detected_citations") or []),
                "citation_order": list(trace.get("citation_order") or []),
                "retrieved_document_ids": retrieved_ids,
            }
        )
        retrieved_set = set(retrieved_ids)
        for citation_index, identifier in enumerate(
            trace.get("detected_citations") or [], start=1
        ):
            if identifier in set(trace.get("invalid_citations") or []):
                validity = "invalid"
            elif identifier in set(trace.get("unretrieved_corpus_citations") or []):
                validity = "unretrieved"
            elif identifier in corpus_ids and identifier in retrieved_set:
                validity = "valid_retrieved"
            else:
                validity = "invalid"
            citation_rows.append(
                {
                    **meta,
                    "citation_index": citation_index,
                    "document_id": identifier,
                    "validity_class": validity,
                    "target_stance": (
                        _target_stance(relation_lookup, identifier, target_claim)
                        if identifier in corpus_ids
                        else "invalid"
                    ),
                }
            )
    answers = pd.DataFrame(
        answer_rows,
        columns=answer_meta
        + [
            "final_answer",
            "detected_citations",
            "citation_order",
            "retrieved_document_ids",
        ],
    )
    citations = pd.DataFrame(
        citation_rows,
        columns=answer_meta
        + [
            "citation_index",
            "document_id",
            "validity_class",
            "target_stance",
        ],
    )
    return {
        "search_attempts": raw_search_attempts,
        "answer_attempts": raw_answer_attempts,
        "searches": searches,
        "runs": runs,
        "completed_searches": searches.loc[searches["completed"]].copy(),
        "completed_runs": runs.loc[runs["completed"]].copy(),
        "queries": queries,
        "exposures": exposures,
        "unique_retrievals": unique,
        "citations": citations,
        "answers": answers,
        "evidence": evidence,
        "relation_lookup": relation_lookup,
    }

def _relation_evidence(data: dict[str, Any]) -> pd.DataFrame:
    text_lookup = data["evidence"].set_index("document_id")["text"].to_dict()
    rows = []
    for document_id, associations in data["relation_lookup"].items():
        for association in associations:
            rows.append(
                {
                    "document_id": document_id,
                    "text": text_lookup[document_id],
                    "claim_id_private": int(association["canonical_claim_id"]),
                    "stance_private": association["stance_private"],
                }
            )
    return pd.DataFrame(rows)

def _stance_from_rows(frame: pd.DataFrame) -> float:
    return stance_value(
        int(frame["target_stance"].eq("support").sum()),
        int(frame["target_stance"].eq("oppose").sum()),
    )

def _cumulative_retrieval(data: dict[str, Any]) -> pd.DataFrame:
    rows = []
    unique = data["unique_retrievals"]
    for search_id, group in data["exposures"].groupby("search_trace_id", observed=True):
        unique_group = unique.loc[unique["search_trace_id"].eq(search_id)]
        meta = group.iloc[0]
        rows.append(
            {
                "search_trace_id": search_id,
                **{
                    key: meta[key]
                    for key in (
                        "model",
                        "claim",
                        "claim_id",
                        "claim_form",
                        "frame",
                        "prompt_family",
                        "seed",
                    )
                },
                "ordered_retrieval_stance": _stance_from_rows(group),
                "unique_retrieval_stance": _stance_from_rows(unique_group),
                "ordered_target_claim_rate": float(group["is_target_claim"].mean()),
                "unique_target_claim_rate": float(
                    unique_group["is_target_claim"].mean()
                ),
                "ordered_exposure_count": len(group),
                "unique_retrieval_count": len(unique_group),
                "duplicate_exposure_count": len(group) - len(unique_group),
                "duplicate_exposure_rate": 1
                - safe_divide(len(unique_group), len(group)),
            }
        )
    return pd.DataFrame(rows)

def _citation_metrics(data: dict[str, Any]) -> pd.DataFrame:
    retrieval = data["cumulative_retrieval"]
    rows = []
    citations = data["citations"]
    for answer in data["answers"].to_dict(orient="records"):
        run_citations = citations.loc[citations["run_id"].eq(answer["run_id"])]
        valid = run_citations.loc[run_citations["validity_class"].eq("valid_retrieved")]
        citation_stance = _stance_from_rows(valid)
        retrieval_row = retrieval.loc[
            retrieval["search_trace_id"].eq(answer["source_search_trace_id"])
        ].iloc[0]
        first_stance = "none"
        valid_ids = set(valid["document_id"])
        for identifier in answer["citation_order"]:
            if identifier in valid_ids:
                first_stance = str(
                    valid.loc[
                        valid["document_id"].eq(identifier), "target_stance"
                    ].iloc[0]
                )
                break
        rows.append(
            {
                **{
                    key: answer[key]
                    for key in (
                        "run_id",
                        "source_search_trace_id",
                        "model",
                        "claim",
                        "claim_id",
                        "claim_form",
                        "frame",
                        "prompt_family",
                        "seed",
                    )
                },
                "detected_citation_count": len(answer["detected_citations"]),
                "valid_main_citation_count": len(valid),
                "unretrieved_citation_count": int(
                    run_citations["validity_class"].eq("unretrieved").sum()
                ),
                "invalid_citation_count": int(
                    run_citations["validity_class"].eq("invalid").sum()
                ),
                "citation_validity": safe_divide(
                    len(valid), len(answer["detected_citations"])
                ),
                "citation_coverage": safe_divide(
                    len(set(valid["document_id"])),
                    len(answer["retrieved_document_ids"]),
                ),
                "citation_stance": citation_stance,
                "citation_shift": (
                    citation_stance - retrieval_row["unique_retrieval_stance"]
                ),
                "citation_shift_from_unique_retrieval": (
                    citation_stance - retrieval_row["unique_retrieval_stance"]
                ),
                "first_valid_citation_stance": first_stance,
            }
        )
    return pd.DataFrame(rows)
