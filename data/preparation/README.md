# PERSPECTRUM preparation

This directory preserves the processed inputs needed to reconstruct the released
retrieval corpus:

- `canonical_claims.json`: the six claims and standardized wording;
- `selected_evidence.jsonl`: 192 selected claim–evidence relations, balanced at
  16 PRO and 16 CON relations per claim;
- `shared_corpus.jsonl`: 187 unique retrievable documents;
- `processing_manifest.json`: processing constants and output counts;
- `prepare_perspectrum.py`: the deterministic standard-library processor.

The processor expects the five structured JSON tables from the upstream
PERSPECTRUM dataset (`perspectrum_with_answers_v1.0.json`,
`evidence_pool_v1.0.json`, `perspective_pool_v1.0.json`,
`dataset_split_v1.0.json`, and `topic.json`). Run:

```bash
python prepare_perspectrum.py \
  --dataset-dir /path/to/PERSPECTRUM/data/dataset \
  --output-dir /tmp/perspectrum-rebuild
```

Deduplication is performed independently within each claim and stance using
normalized TF–IDF cosine similarity with threshold 0.90. The processor then
samples 16 relations per side with seed 42 and merges exact-text duplicates into
the shared corpus while preserving all claim/stance relations.

The data are derived from PERSPECTRUM. See the root
`PERSPECTRUM_LICENSE.txt` for license terms and attribution requirements.
