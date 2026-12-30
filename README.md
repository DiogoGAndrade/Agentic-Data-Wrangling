# Agentic Data Wrangling

[![CI](https://github.com/DiogoGAndrade/Agentic-Data-Wrangling/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DiogoGAndrade/Agentic-Data-Wrangling/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-5c5a54)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-5c5a54)

**An auditable, LLM-powered assistant for data wrangling.** The model proposes, the guardrails dispose.

**[Static walkthrough](https://diogogandrade.github.io/Agentic-Data-Wrangling-Demonstration/)** · [Case study](https://diogo-andrade-portfolio.dcsgandrade.workers.dev/projects/agentic-data-wrangling/) · [Evaluation](evaluation/README.md)

| | |
|---|---|
| **Problem** | A language model can suggest a plausible cleaning plan that quietly makes the downstream model worse. |
| **Solution** | A local model proposes the plan, nine fixed rules rewrite or remove unsafe steps, and an engine runs the result and logs every change. |
| **Result** | On the hardest datasets, none of 96 comparisons was meaningfully worse than no cleaning, and a 3B model matched a 14B one. |
| **Data** | Nine datasets, not redistributed here. Aggregate scores are in [`evaluation/results/`](evaluation/results/). |
| **Demo** | A static page that illustrates the interface. The real application runs locally with [Ollama](https://ollama.com). |

![Change in score after rule-checked AI cleaning on the hardest datasets: gains for linear and nearest-neighbour models, almost none for tree-based models](docs/social-preview.png)

Built for a Master's thesis in Data Science and Advanced Analytics at NOVA IMS.

## Results

The study compares five conditions across nine datasets, eight open-weight language models from 3B to 14B
parameters and four downstream algorithms, with five-fold cross-validation. A win or a loss is a change larger
than the fold-to-fold standard deviation.

| Proposed system (C4) against no cleaning (C0) | Wins | Ties | Losses |
|---|---|---|---|
| Hardest datasets, looser threshold | 32 | 64 | 0 |
| Hardest datasets, stricter threshold | 24 | 72 | 0 |
| Held-out datasets | 2 | 22 | 0 |

The looser threshold is the baseline's standard deviation. The stricter one adds the system's own.

**What these figures do not show**

- **The wins are not independent.** They are three or four dataset and algorithm cells repeated across eight
  models, whose plans converge once the rules are applied.
- **One development dataset did get slightly worse.** On Adult with logistic regression there are eight small
  losses, one per language model, of 0.0027 to 0.0028 F1-macro against a threshold of 0.0023.
- **There are no significance tests**, because per-fold scores were not saved.
- **The usability evidence is small:** a mean SUS score of 80.0 from five participants.

New to this repository and starting from zero? Read [SETUP.md](SETUP.md) first; it walks
through installing every dependency, pulling models, and running both the app and the
evaluation pipeline on a clean machine.

## What it does

- Profiles an uploaded tabular dataset and flags quality issues (missingness, ID-like
  columns, high cardinality, outliers).
- Asks a local LLM (via [Ollama](https://ollama.com)) for a cleaning plan, given the
  dataset profile and the downstream model the data will feed.
- Validates the plan against a typed schema, then rewrites unsafe actions through nine
  guardrail rules (for example, forcing median imputation for KNN, injecting feature
  scaling for linear models, rejecting actions that target columns absent from the
  dataset).
- Executes the corrected plan deterministically and writes a full audit trail: the raw
  LLM output, the sanitised plan, the execution log, and timing.
- Exports the cleaned dataset, the audit log, and the plan for reproducibility.

## Project layout

```
App/            Streamlit user interface (main.py)
engine/         Core logic
  actions.py            Pure cleaning-action executors
  cleaning_pipeline.py  Per-fold pipeline assembly and guardrail enforcement
  prognostics.py        Quality and leakage diagnostics
  provenance.py         Audit-trail logging
  schemas.py             Pydantic schema for the LLM plan
  profile_dataset.py    Dataset profiling
  config.py              Single source of truth for the random seed and dataset list
llm/            LLM interface
  ollama_client.py       Local model calls
  prompt_templates.py    System and plan prompts (C2/C3/C4 conditions)
  json_utils.py          Robust JSON extraction from model output
evaluation/     Experiment harness, condition contexts, and analysis scripts
tests/          Unit tests for actions and guardrails, and checks on the reported figures
data/scripts/   Dataset preparation scripts (the data itself is not included)
user_study/     Questionnaire instruments, reconstructed task instructions,
                and de-identified responses
```

Datasets, `debug/` and `evaluation/outputs/` are not version-controlled (see `.gitignore`).
[evaluation/README.md](evaluation/README.md) lists the dataset sources, the committed results
and the known gaps in reproducibility.

## Quick start

```bash
pip install -r requirements.txt
streamlit run App/main.py
```

Open the local URL Streamlit prints, upload a CSV, choose a model, generate a cleaning
plan, review each step, and execute.

## Tests

```bash
pip install pytest
pytest
```

The tests need no dataset, no Ollama and no download. They cover the cleaning actions, the
guardrails in `evaluation/enforce_c4_v3.py`, and the figures in this README against the
committed results. The inline guardrails in `evaluation/prepare_conditions.py` are **not**
unit-tested; the experiment runs exercise them.

## Evaluation conditions

| Condition | LLM | Model-aware | Guardrails | Role |
|-----------|-----|-------------|------------|------|
| C0 | no  | no  | no            | Raw baseline |
| C1 | no  | no  | deterministic | Generic pipeline |
| C2 | yes | no  | no            | LLM, dataset context only |
| C3 | yes | yes | no            | Model-aware LLM, no safety |
| C4 | yes | yes | yes (9 rules) | Proposed system |

The canonical guardrail enforcement path is the inline logic in
`evaluation/prepare_conditions.py`. `evaluation/enforce_c4_v3.py` is an earlier
post-hoc enforcement approach, retained only for provenance of the Phase C runs.

## Reproducing the benchmark

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all_models.ps1
```

This pulls and runs every model in the `$models` list, generates plans for every
condition, runs the downstream cross-validated evaluation, and consolidates results
into `evaluation/outputs/MASTER_RESULTS_TABLE.csv` and `MASTER_PLAN_QUALITY.csv`. See
[SETUP.md](SETUP.md) for the full prerequisites.

## License

MIT. See [LICENSE](LICENSE).
