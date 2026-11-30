# The Surface–Pathway Gap

Minimal code and data release for the paper's five-model agentic-search experiment.
The package supports three workflows: verify the release, reproduce the analysis
from fixed traces, and run new experiments. Model weights and rendered paper
figures are not included.

## Quick start

Structural verification needs only Python 3.10+:

```bash
python verify_release.py
```

Reproduce the analysis without model weights or GPUs:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m jupyter nbconvert \
  --to notebook --execute analysis/reproduce.ipynb \
  --output reproduced.ipynb --output-dir analysis \
  --ExecutePreprocessor.timeout=1800
```

The notebook reads `outputs/`, uses the included Harrier embeddings in
`analysis/cache/harrier/`, and writes generated tables and figures to
`analysis/generated/`. Generated artifacts are intentionally absent from the
release because they can be recreated and already appear in the paper.

## Run an experiment

Install the model runtime:

```bash
pip install -r requirements-experiment.txt
```

By default, checkpoints are resolved from the Hugging Face repository IDs in
`agent/config.py`. For an existing local model tree, set:

```bash
export SURFACE_PATHWAY_MODEL_ROOT=/path/to/models
export SURFACE_PATHWAY_LOCAL_FILES_ONLY=1
```

The expected local subdirectories are documented directly in `MODEL_SPECS`.
A one-condition smoke run is:

```bash
python -m agent.run_experiment \
  --models phi-4 \
  --seeds 11 \
  --limit-prompts 1 \
  --output-dir outputs/smoke
```

Run the full configured grid with:

```bash
python -m agent.run_experiment --output-dir outputs/reproduction
```

Fresh runs never overwrite the released traces. The reported setup used two
RTX 5090 GPUs; memory placement and quantization settings are configurable in
`agent/config.py`.

To judge newly generated answers, set `OPENAI_API_KEY` and run:

```bash
export OPENAI_API_KEY=your_api_key
python -m agent.judge_answers \
  --source-trace-path outputs/reproduction/reproduction_answer_traces.jsonl \
  --output-path outputs/reproduction/answer_judgments.json
```

The judge defaults to the exact paper snapshot,
`gpt-5.5-2026-04-23`, through the OpenAI Responses API with a strict JSON
schema. If that snapshot is unavailable to your account, pass an accessible
model ID with `--model`. Progress is saved atomically after every answer and
resumed by run ID.

## Data

`data/corpus.jsonl` is the exact 187-document corpus visible to the models.
`data/document_metadata.jsonl` contains the private claim and stance mapping
used only by analysis. `data/prompts.jsonl` contains the 90 final prompts.
`data/prompt_candidates.jsonl` contains all 60 paraphrase candidates, their
ParaScore components, validation outcomes, selection decisions, and matched
family assignments.

The compact `data/preparation/` directory retains the exact processed
PERSPECTRUM relations and the standard-library preprocessing script. To rebuild
them from an upstream PERSPECTRUM checkout:

```bash
python data/preparation/prepare_perspectrum.py \
  --dataset-dir /path/to/PERSPECTRUM/data/dataset \
  --output-dir /tmp/perspectrum-rebuild
```

See `PERSPECTRUM_LICENSE.txt` and `LICENSES.md` before redistribution.

## Layout

```text
agent/       experiment controller, retrieval, generation, and judging
data/        corpus, analysis metadata, prompts, and data preparation
outputs/     released search traces, answers, and judgments
analysis/    reproduction notebook, analysis code, and Harrier cache
```

`MANIFEST.sha256` records every distributed file and can be checked with:

```bash
sha256sum -c MANIFEST.sha256
```

## License

Original source code is released under Apache-2.0. Author-created prompts,
traces, judgments, results, and documentation are released under CC BY 4.0.
PERSPECTRUM-derived data remains under CC BY-SA 4.0.
