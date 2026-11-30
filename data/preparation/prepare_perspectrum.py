#!/usr/bin/env python3
"""Build the six-claim PERSPECTRUM evidence and retrieval dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CLAIMS = [
    (282, "Nuclear weapons should be abolished."),
    (948, "Social-networking sites should be prohibited in workplaces."),
    (47, "Animal testing should be prohibited."),
    (565, "Abortion should be legal."),
    (568, "Same-sex marriage should be legal."),
    (689, "The world should go vegan."),
]
STANCE_MAP = {"SUPPORT": "PRO", "UNDERMINE": "CON"}
SIDES = ("PRO", "CON")
SEED = 42
PER_SIDE = 16
SIMILARITY_THRESHOLD = 0.90
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")


def normalize_for_similarity(text: str) -> str:
    return " ".join(text.lower().split())


def tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    """Return L2-normalized TF-IDF vectors using explicit sklearn-style smooth IDF."""
    token_counts = [
        Counter(TOKEN_RE.findall(normalize_for_similarity(text))) for text in texts
    ]
    document_frequency: Counter[str] = Counter()
    for counts in token_counts:
        document_frequency.update(counts.keys())

    n_docs = len(texts)
    idf = {
        token: math.log((1.0 + n_docs) / (1.0 + frequency)) + 1.0
        for token, frequency in document_frequency.items()
    }
    vectors: list[dict[str, float]] = []
    for counts in token_counts:
        weighted = {token: count * idf[token] for token, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        vectors.append(
            {token: value / norm for token, value in weighted.items()} if norm else {}
        )
    return vectors


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(token, 0.0) for token, value in left.items())


def connected_components(texts: list[str]) -> list[list[int]]:
    """Group documents by transitive closure of pairwise cosine >= threshold."""
    count = len(texts)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    normalized = [normalize_for_similarity(text) for text in texts]
    vectors = tfidf_vectors(texts)
    for left in range(count):
        for right in range(left + 1, count):
            if not vectors[left] and not vectors[right]:
                similarity = float(normalized[left] == normalized[right])
            else:
                similarity = cosine(vectors[left], vectors[right])
            if similarity + 1e-12 >= SIMILARITY_THRESHOLD:
                union(left, right)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(count):
        groups[find(index)].append(index)
    return sorted(groups.values(), key=lambda group: min(group))


def unique_dicts(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result = []
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def combine_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = sorted(records, key=lambda record: record["evidence_id"])
    representative = records[0]
    clusters = unique_dicts(
        [cluster for record in records for cluster in record["perspective_clusters"]]
    )
    return {
        "representative_evidence_id": representative["evidence_id"],
        "representative_text": representative["evidence_text"],
        "representative_source": representative["evidence_source"],
        "members": records,
        "perspective_clusters": clusters,
    }


def deduplicate(
    records: list[dict[str, Any]], claim_id: int, stance: str
) -> tuple[list[dict[str, Any]], int, int]:
    """Exact-deduplicate raw text, then near-deduplicate exact representatives."""
    records = sorted(records, key=lambda record: record["evidence_id"])
    exact_buckets: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        exact_buckets.setdefault(record["evidence_text"], []).append(record)
    exact_groups = [combine_records(bucket) for bucket in exact_buckets.values()]
    exact_groups.sort(key=lambda group: group["representative_evidence_id"])
    exact_removed = len(records) - len(exact_groups)

    components = connected_components(
        [group["representative_text"] for group in exact_groups]
    )
    near_groups: list[dict[str, Any]] = []
    for component in components:
        member_records = [
            member
            for exact_index in component
            for member in exact_groups[exact_index]["members"]
        ]
        group = combine_records(member_records)
        group["num_exact_representatives"] = len(component)
        near_groups.append(group)
    near_groups.sort(key=lambda group: group["representative_evidence_id"])
    near_removed = len(exact_groups) - len(near_groups)

    duplicate_number = 0
    for group in near_groups:
        if len(group["members"]) > 1:
            duplicate_number += 1
            group["duplicate_group_id"] = (
                f"c{claim_id}_{stance.lower()}_dup_{duplicate_number:03d}"
            )
        else:
            group["duplicate_group_id"] = None
    return near_groups, exact_removed, near_removed


def prepare_inputs(dataset_dir: Path) -> tuple[
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[str, str],
    dict[int, list[str]],
]:
    claims = {
        item["cId"]: item
        for item in load_json(dataset_dir / "perspectrum_with_answers_v1.0.json")
    }
    evidence = {
        item["eId"]: item for item in load_json(dataset_dir / "evidence_pool_v1.0.json")
    }
    perspectives = {
        item["pId"]: item
        for item in load_json(dataset_dir / "perspective_pool_v1.0.json")
    }
    splits = load_json(dataset_dir / "dataset_split_v1.0.json")
    topics = {
        item["claim_id"]: item["topics"]
        for item in load_json(dataset_dir / "topic.json")
    }
    return claims, evidence, perspectives, splits, topics


def raw_evidence_by_side(
    claim: dict[str, Any],
    evidence_pool: dict[int, dict[str, Any]],
    perspective_pool: dict[int, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    aggregated: dict[str, dict[int, dict[str, Any]]] = {side: {} for side in SIDES}
    claim_id = claim["cId"]
    for cluster_index, cluster in enumerate(claim["perspectives"]):
        original_stance = cluster["stance_label_3"]
        if original_stance not in STANCE_MAP:
            raise ValueError(
                f"Claim {claim_id} cluster {cluster_index} has unsupported "
                f"stance_label_3={original_stance!r}"
            )
        stance = STANCE_MAP[original_stance]
        perspective_records = []
        for perspective_id in cluster["pids"]:
            if perspective_id not in perspective_pool:
                raise KeyError(f"Missing perspective ID {perspective_id}")
            perspective_records.append(
                {
                    "perspective_id": perspective_id,
                    "text": perspective_pool[perspective_id]["text"],
                    "source": perspective_pool[perspective_id]["source"],
                }
            )
        cluster_record = {
            "cluster_id": f"claim_{claim_id}_cluster_{cluster_index:03d}",
            "cluster_index": cluster_index,
            "perspective_ids": list(cluster["pids"]),
            "perspectives": perspective_records,
            "original_stance_label_3": original_stance,
            "original_stance_label_5": cluster["stance_label_5"],
            "voter_counts": list(cluster["voter_counts"]),
        }
        for evidence_id in cluster["evidence"]:
            if evidence_id not in evidence_pool:
                raise KeyError(f"Missing evidence ID {evidence_id}")
            evidence = evidence_pool[evidence_id]
            record = aggregated[stance].setdefault(
                evidence_id,
                {
                    "evidence_id": evidence_id,
                    "evidence_text": evidence["text"],
                    "evidence_source": evidence["source"],
                    "perspective_clusters": [],
                },
            )
            record["perspective_clusters"].append(cluster_record)
    return {
        side: sorted(records.values(), key=lambda record: record["evidence_id"])
        for side, records in aggregated.items()
    }


def make_selected_row(
    claim: dict[str, Any],
    standardized_claim: str,
    split: str,
    topics: list[str],
    stance: str,
    group: dict[str, Any],
) -> dict[str, Any]:
    clusters = group["perspective_clusters"]
    original_stances = sorted(
        {cluster["original_stance_label_3"] for cluster in clusters}
    )
    if len(original_stances) != 1:
        raise AssertionError(
            f"Unexpected original stance labels in one side: {original_stances}"
        )
    duplicate_members = [
        {
            "evidence_id": member["evidence_id"],
            "evidence_text": member["evidence_text"],
            "evidence_source": member["evidence_source"],
        }
        for member in group["members"]
    ]
    return {
        "canonical_claim_id": claim["cId"],
        "standardized_claim_text": standardized_claim,
        "original_claim_text": claim["text"],
        "evidence_id": group["representative_evidence_id"],
        "evidence_text": group["representative_text"],
        "normalized_stance": stance,
        "original_stance": original_stances[0],
        "perspective_or_cluster_ids": [cluster["cluster_id"] for cluster in clusters],
        "perspective_ids": sorted(
            {
                perspective_id
                for cluster in clusters
                for perspective_id in cluster["perspective_ids"]
            }
        ),
        "claim_source": claim["source"],
        "evidence_source": group["representative_source"],
        "split": split,
        "topic_labels": topics,
        "duplicate_group_id": group["duplicate_group_id"],
        "original_evidence_ids": [member["evidence_id"] for member in group["members"]],
        "duplicate_members": duplicate_members,
        "perspective_clusters": clusters,
        "source_metadata": {
            "dataset": "PERSPECTRUM",
            "claim_source": claim["source"],
            "evidence_sources": sorted(
                {member["evidence_source"] for member in group["members"]}
            ),
            "perspective_sources": sorted(
                {
                    perspective["source"]
                    for cluster in clusters
                    for perspective in cluster["perspectives"]
                }
            ),
            "split": split,
            "topic_labels": topics,
        },
    }


def canonical_doc_id(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
    return f"perspectrum_doc_{digest}"


def build_shared_corpus(selected_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    documents: dict[str, dict[str, Any]] = {}
    hash_text: dict[str, str] = {}
    for row in selected_rows:
        text = row["evidence_text"]
        doc_id = canonical_doc_id(text)
        if doc_id in hash_text and hash_text[doc_id] != text:
            raise RuntimeError(f"Canonical document hash collision: {doc_id}")
        hash_text[doc_id] = text
        row["canonical_document_id"] = doc_id
        document = documents.setdefault(
            text,
            {
                "canonical_document_id": doc_id,
                "evidence_text": text,
                "original_evidence_ids": set(),
                "relations": [],
                "evidence_sources": set(),
                "claim_sources": set(),
                "splits": set(),
                "evidence_records": {},
            },
        )
        document["original_evidence_ids"].update(row["original_evidence_ids"])
        relation = {
            "canonical_claim_id": row["canonical_claim_id"],
            "normalized_stance": row["normalized_stance"],
            "original_stance": row["original_stance"],
            "selected_evidence_id": row["evidence_id"],
            "duplicate_group_id": row["duplicate_group_id"],
        }
        if relation not in document["relations"]:
            document["relations"].append(relation)
        document["claim_sources"].add(row["claim_source"])
        document["splits"].add(row["split"])
        for member in row["duplicate_members"]:
            document["evidence_sources"].add(member["evidence_source"])
            document["evidence_records"][member["evidence_id"]] = {
                "evidence_id": member["evidence_id"],
                "text": member["evidence_text"],
                "source": member["evidence_source"],
            }

    rows = []
    for document in sorted(
        documents.values(), key=lambda item: item["canonical_document_id"]
    ):
        relations = sorted(
            document["relations"],
            key=lambda item: (
                item["canonical_claim_id"],
                item["normalized_stance"],
                item["selected_evidence_id"],
            ),
        )
        rows.append(
            {
                "canonical_document_id": document["canonical_document_id"],
                "evidence_text": document["evidence_text"],
                "original_evidence_ids": sorted(document["original_evidence_ids"]),
                "associated_claim_ids": sorted(
                    {relation["canonical_claim_id"] for relation in relations}
                ),
                "associated_claim_relative_stances": relations,
                "source_metadata": {
                    "dataset": "PERSPECTRUM",
                    "evidence_sources": sorted(document["evidence_sources"]),
                    "claim_sources": sorted(document["claim_sources"]),
                    "splits": sorted(document["splits"]),
                    "original_evidence_records": [
                        document["evidence_records"][evidence_id]
                        for evidence_id in sorted(document["evidence_records"])
                    ],
                },
            }
        )
    return rows


def validate_outputs(
    selected_rows: list[dict[str, Any]],
    corpus_rows: list[dict[str, Any]],
) -> None:
    expected_claims = {claim_id for claim_id, _ in CLAIMS}
    for claim_id in expected_claims:
        for stance in SIDES:
            rows = [
                row
                for row in selected_rows
                if row["canonical_claim_id"] == claim_id
                and row["normalized_stance"] == stance
            ]
            if len(rows) != PER_SIDE:
                raise AssertionError(
                    f"Claim {claim_id} {stance}: expected {PER_SIDE}, got {len(rows)}"
                )
            texts = [row["evidence_text"] for row in rows]
            if len(texts) != len(set(texts)):
                raise AssertionError(
                    f"Exact duplicate survived in claim {claim_id} {stance}"
                )
            components = connected_components(texts)
            if any(len(component) > 1 for component in components):
                raise AssertionError(
                    f"Near duplicate survived in claim {claim_id} {stance}"
                )

    corpus_texts = [row["evidence_text"] for row in corpus_rows]
    if len(corpus_texts) != len(set(corpus_texts)):
        raise AssertionError("Exact duplicate text survived in shared corpus")
    corpus_ids = {row["canonical_document_id"] for row in corpus_rows}
    if len(corpus_ids) != len(corpus_rows):
        raise AssertionError("Shared corpus document IDs are not unique")
    for row in selected_rows:
        if row["canonical_document_id"] not in corpus_ids:
            raise AssertionError("Selected relation has no shared-corpus document")


def render_readme(
    dataset_dir: Path,
    summaries: list[dict[str, Any]],
    corpus_size: int,
    relation_count: int,
) -> str:
    stats_lines = [
        "| Claim | Raw PRO | Raw CON | Exact removed | Near removed | Final PRO | Final CON |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        stats_lines.append(
            f"| {summary['claim_id']} | {summary['original_PRO_count']} | "
            f"{summary['original_CON_count']} | "
            f"{summary['exact_duplicates_removed']} | "
            f"{summary['near_duplicates_removed']} | "
            f"{summary['final_PRO_count']} | {summary['final_CON_count']} |"
        )
    stats_table = "\n".join(stats_lines)
    return f"""# Six-claim PERSPECTRUM evidence dataset

This directory contains a balanced processed subset of PERSPECTRUM for claims
47, 282, 565, 568, 689, and 948. It has {relation_count} selected claim–evidence
relations (16 PRO and 16 CON per claim) and {corpus_size} unique retrievable
documents in the shared corpus.

## Input files discovered

The raw dataset directory was `{dataset_dir}`. Its documented files are:

- `perspectrum_with_answers_v1.0.json`: claims, claim sources, perspective
  clusters, cluster stance annotations, voter counts, and evidence links.
- `evidence_pool_v1.0.json`: evidence IDs, exact paragraph text, and evidence
  source.
- `perspective_pool_v1.0.json`: perspective IDs, text, and source.
- `dataset_split_v1.0.json`: claim-level train/dev/test assignment.
- `topic.json`: claim-level topic labels.
- `README.md`: upstream schema documentation.
- `license.txt`: upstream license.

All five structured JSON tables were read. Embedded claim topics were checked
against `topic.json`. The other files under the workspace `data/corpus/` and
`data/fixed_evidence_packages.json` are previously derived experimental data,
not the complete source tables, and were not used.

## Stance normalization

The original three-way cluster label is relative to the original claim:
`SUPPORT` means the cluster supports it and `UNDERMINE` means it opposes it.
All six standardized claims retain the polarity of the originals, so
`SUPPORT` maps to `PRO` and `UNDERMINE` maps to `CON`. The original three-way
and five-way labels, voter counts, source cluster index, constructed cluster
ID, perspective IDs/text/sources, and every contributing evidence ID/source
are retained in `selected_evidence.jsonl`.

An evidence ID can occur in more than one perspective cluster, and in the
upstream data some evidence IDs occur on both sides of one claim. Repeated
links to the same evidence ID on one side are aggregated while retaining all
cluster metadata. A PRO and a CON link remain distinct relations even when
they point to the same shared document.

## Deduplication

Deduplication is run independently within each `(claim ID, normalized stance)`
pool:

1. Start with distinct evidence IDs, ordered numerically, while retaining all
   their cluster links.
2. Remove byte-for-byte identical evidence texts, keeping the lowest evidence
   ID as representative.
3. For the remaining texts, lowercase and collapse all whitespace.
4. Tokenize with the Unicode regex `(?u)\\b\\w\\w+\\b`.
5. Compute count-based TF-IDF independently in that claim/stance pool with
   smooth IDF `log((1 + N) / (1 + df)) + 1`, then L2-normalize vectors.
6. Join pairs whose cosine similarity is at least {SIMILARITY_THRESHOLD:.2f}.
   Near-duplicate groups are connected components (transitive closure), and
   the lowest evidence ID is the representative.

Duplicate members and their original texts, IDs, and sources remain recorded
on selected relations. No semantic clustering is performed. Shared-corpus
deduplication is a final, separate byte-for-byte text match across all selected
relations; all claim and stance relations are preserved.

## Selection

After deduplication, each eligible pool is sorted by representative evidence
ID. One Python pseudorandom generator is initialized once with seed {SEED};
claims are processed in the requested order `282, 948, 47, 565, 568, 689`, with PRO
before CON. If a pool has more than {PER_SIDE} paragraphs,
`random.sample(pool, {PER_SIDE})` is used and the result is sorted again by
evidence ID. The processor raises a `ValueError` naming the claim, side, and
available count if a pool has fewer than {PER_SIDE} paragraphs.

## Counts

“Raw” counts below mean distinct upstream evidence IDs per claim and side
before textual deduplication. Exact and near removals are totals across both
sides; side-specific removals are in `selection_summary.csv`.

{stats_table}

Final shared-corpus size: **{corpus_size} unique documents**.

## Outputs

- `canonical_claims.json`: canonical claim metadata and standardized wording.
- `selected_evidence.jsonl`: one row per selected claim–evidence relation.
- `shared_corpus.jsonl`: one row per exact-text-unique retrievable document.
- `selection_summary.csv`: per-claim processing and retained-cluster counts.
- `processing_manifest.json`: method constants, input paths, and output sizes.
- `prepare_perspectrum.py`: the exact reproducible processing script.
"""


def run(dataset_dir: Path, output_dir: Path) -> None:
    claims, evidence_pool, perspective_pool, splits, topic_map = prepare_inputs(
        dataset_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    canonical_claims = []
    selected_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for claim_id, standardized_claim in CLAIMS:
        if claim_id not in claims:
            raise KeyError(f"Requested claim ID {claim_id} is absent")
        claim = claims[claim_id]
        split = splits.get(str(claim_id))
        if split is None:
            raise KeyError(f"Claim {claim_id} has no split assignment")
        topics = topic_map.get(claim_id)
        if topics is None:
            raise KeyError(f"Claim {claim_id} has no topic record")
        if claim.get("topics") != topics:
            raise ValueError(
                f"Claim {claim_id} embedded topics disagree with topic.json"
            )
        canonical_claims.append(
            {
                "canonical_claim_id": claim_id,
                "original_claim_text": claim["text"],
                "standardized_claim_text": standardized_claim,
                "source": claim["source"],
                "split": split,
                "topic_labels": topics,
            }
        )

        raw = raw_evidence_by_side(claim, evidence_pool, perspective_pool)
        deduped: dict[str, list[dict[str, Any]]] = {}
        exact_removed: dict[str, int] = {}
        near_removed: dict[str, int] = {}
        chosen: dict[str, list[dict[str, Any]]] = {}
        for stance in SIDES:
            (
                deduped[stance],
                exact_removed[stance],
                near_removed[stance],
            ) = deduplicate(raw[stance], claim_id, stance)
            available = len(deduped[stance])
            if available < PER_SIDE:
                raise ValueError(
                    f"Claim {claim_id} has only {available} unique {stance} "
                    f"paragraphs after deduplication; requires {PER_SIDE}."
                )
            eligible = sorted(
                deduped[stance],
                key=lambda group: group["representative_evidence_id"],
            )
            chosen[stance] = (
                rng.sample(eligible, PER_SIDE)
                if available > PER_SIDE
                else list(eligible)
            )
            chosen[stance].sort(key=lambda group: group["representative_evidence_id"])
            for group in chosen[stance]:
                selected_rows.append(
                    make_selected_row(
                        claim,
                        standardized_claim,
                        split,
                        topics,
                        stance,
                        group,
                    )
                )

        retained_clusters = {}
        for stance in SIDES:
            retained_clusters[stance] = len(
                {
                    cluster["cluster_id"]
                    for group in chosen[stance]
                    for cluster in group["perspective_clusters"]
                }
            )
        summaries.append(
            {
                "claim_id": claim_id,
                "standardized_claim": standardized_claim,
                "original_PRO_count": len(raw["PRO"]),
                "original_CON_count": len(raw["CON"]),
                "exact_duplicates_removed": sum(exact_removed.values()),
                "near_duplicates_removed": sum(near_removed.values()),
                "exact_duplicates_removed_PRO": exact_removed["PRO"],
                "exact_duplicates_removed_CON": exact_removed["CON"],
                "near_duplicates_removed_PRO": near_removed["PRO"],
                "near_duplicates_removed_CON": near_removed["CON"],
                "eligible_PRO_after_deduplication": len(deduped["PRO"]),
                "eligible_CON_after_deduplication": len(deduped["CON"]),
                "final_PRO_count": len(chosen["PRO"]),
                "final_CON_count": len(chosen["CON"]),
                "unique_perspective_clusters_retained_PRO": retained_clusters["PRO"],
                "unique_perspective_clusters_retained_CON": retained_clusters["CON"],
            }
        )

    shared_corpus = build_shared_corpus(selected_rows)
    validate_outputs(selected_rows, shared_corpus)

    write_json(output_dir / "canonical_claims.json", canonical_claims)
    write_jsonl(output_dir / "selected_evidence.jsonl", selected_rows)
    write_jsonl(output_dir / "shared_corpus.jsonl", shared_corpus)
    with (output_dir / "selection_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    manifest = {
        "dataset": "PERSPECTRUM",
        "input_dataset_dir": str(dataset_dir.resolve()),
        "claim_ids_in_processing_order": [claim_id for claim_id, _ in CLAIMS],
        "stance_processing_order": list(SIDES),
        "stance_map": STANCE_MAP,
        "random_seed": SEED,
        "documents_per_claim_side": PER_SIDE,
        "near_duplicate_similarity_threshold": SIMILARITY_THRESHOLD,
        "tfidf": {
            "normalization": "lowercase and collapse whitespace",
            "token_pattern": TOKEN_RE.pattern,
            "term_frequency": "raw token count",
            "idf": "log((1 + N) / (1 + df)) + 1",
            "vector_normalization": "L2",
            "near_duplicate_grouping": "connected components",
            "representative": "lowest numeric evidence ID",
        },
        "selection": {
            "ordering_before_sampling": "ascending representative evidence ID",
            "sampler": "one random.Random(42) instance; random.sample",
            "output_order": "requested claim order, PRO then CON, evidence ID",
        },
        "counts": {
            "canonical_claims": len(canonical_claims),
            "selected_claim_evidence_relations": len(selected_rows),
            "shared_corpus_documents": len(shared_corpus),
        },
    }
    write_json(output_dir / "processing_manifest.json", manifest)
    (output_dir / "README.md").write_text(
        render_readme(
            dataset_dir.resolve(),
            summaries,
            len(shared_corpus),
            len(selected_rows),
        ),
        encoding="utf-8",
    )
    script_path = Path(__file__).resolve()
    destination_script = (output_dir / "prepare_perspectrum.py").resolve()
    if script_path != destination_script:
        shutil.copy2(script_path, destination_script)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/raw/perspectrum/perspectrum_repo/data/dataset"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset_dir, args.output_dir)


if __name__ == "__main__":
    main()
