# Evaluation

How the experiments are organised, what is committed, and what you need to run them again.

## Committed results

Aggregate scores only, in [`results/`](results/). There are no dataset rows and no per-fold scores.

| File | Contents |
|---|---|
| `PHASE_C_RESULTS_CURATED.csv` | Hardest datasets: raw baseline (C0) and proposed system (C4), 8 language models by 12 dataset and algorithm cells |
| `ABLATION_EMPTY_PLAN.csv` | The same cells with the guardrails applied to an empty plan, so without a language model |
| `phase_b_scorecard_primary_corrected.csv` | Held-out datasets: C0 against C4 with the win, tie or loss verdict |
| `MASTER_RESULTS_TABLE.csv` | Development and held-out datasets, all conditions |
| `historical/C4_DEVELOPMENT_UNVERIFIED_PLANS.csv` | 128 earlier C4 rows, kept for the record and **not part of any reported figure** |

`tests/test_reported_results.py` checks the figures in the main README against these files.

**C4 rows on the development datasets.** Use the rows whose `condition` ends in the downstream algorithm, for
example `C4_qwen2.5_3b_logreg`. `run_c4_all.py` writes one result file per algorithm, and `consolidate_results.py`
then keeps only the row where the algorithm matches the plan.

**Historical C4 rows.** The 128 rows in `historical/` have no algorithm in their name, for example
`C4_qwen2.5_3b`. Each one was traced to a result file such as `results_c4_qwen2.5_3b.csv`, but that file does not
record which plan was used, and no run log survives. Without the name, the consolidator cannot check that the plan
was written for the algorithm being scored. Only 63 of the 128 equal the reported value for the same cell, and the
largest drop against no cleaning is 0.0494 F1-macro, on Adult with logistic regression. They are not comparable
with the reported results.

**C4 rows on the held-out datasets.** Here the reported scorecard matches the 20 rows *without* an algorithm in
their name (`C4_bank_phase_b`, and `C4_qwen2.5_3b` and `C4_qwen2.5_14b` on Heart and House Prices), so they stay in the
master table. The rows that do name an algorithm hold other values in 10 of the 24 cells. The only one that
would change a verdict is Bank with KNN: 0.6690 instead of 0.7011, a loss instead of a tie.

All 24 cells were run again on 30 December 2026 from the stored plans, with the package versions in
`requirements.lock.txt`. Every cell gave the scorecard value to four decimals except Bank with logistic
regression (0.7465 instead of 0.7471, still a tie). Newer versions of scikit-learn change the random forest scores:
with 1.9.1, the Bank baseline is 0.7719 instead of 0.7010.

**"Curated" plans.** `run_phase_c_curated.py` does not call a language model. It evaluates plan files already
on disk, described in the script as "curated and original". Those plan files are not in this repository.

## Datasets

No dataset is redistributed here. Each keeps its own terms.

| Name in the code | Dataset | Source | Used for |
|---|---|---|---|
| `adult` | Adult | [UCI](https://archive.ics.uci.edu/dataset/2/adult) | Development |
| `diabetes` | Diabetes 130-US Hospitals | [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) | Development |
| `student` | Student Performance | [UCI](https://archive.ics.uci.edu/dataset/320/student+performance) | Development |
| `life_expectancy` | Life Expectancy (WHO) | [Kaggle](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who) | Development, regression |
| `heart` | Heart Disease | [UCI](https://archive.ics.uci.edu/dataset/45/heart+disease) | Held out |
| `bank` | Bank Marketing | [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) | Held out |
| `house_prices` | House Prices | [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) | Held out, regression |
| `support2_clf`, `support2_reg` | SUPPORT2 | [UCI](https://archive.ics.uci.edu/dataset/880/support2) | Hardest datasets |
| `platform` | Synthetic e-commerce data: 5,000 invented users, target `purchased`, `age` missing in 48.9% of rows by design | Simulated for the 365 Data Science [ML Process course](https://github.com/PlayingNumbers/ML_Process_Course) (`clv_data.csv`) | Hardest datasets |

Every script reads `data/exports/<name>/c0_raw.csv`. `data/scripts/prepare_datasets.py` writes that file for the
seven development and held-out datasets, from the paths you give it:

```bash
python data/scripts/prepare_datasets.py --adult-data path/to/adult.data --adult-test path/to/adult.test
python data/scripts/prepare_datasets.py --heart-csv path/to/heart.csv
```

Run it with `--help` for the other options.

## Scripts

| Step | Script |
|---|---|
| Write plans and prepared data | `prepare_conditions.py` |
| Score one set of plans | `run_experiments.py` |
| Run C3 or C4 over every context | `run_c3_all.py`, `run_c4_all.py` |
| Held-out datasets | `../run_phase_b.ps1`, then `build_phase_b_scorecard_primary.py` |
| Hardest datasets | `run_phase_c.py`, `run_phase_c_curated.py`, `run_ablation_empty_plan.py` |
| Merge results | `consolidate_results.py`, `plan_quality.py` |
| Figures | `generate_thesis_figures_final.py` |

New outputs go to `evaluation/outputs/`, which Git ignores.

## Known gaps in reproducibility

- The stored plan files are not independent across language models. On SUPPORT2, all eight models share one
  identical file, so those scores do not compare the models with each other.
- There is no script here that turns the raw SUPPORT2 and `platform` files into `c0_raw.csv`.
  For `platform`, the prepared file drops the two index columns and sets `purchased` to 1 when `purchases` is above 0.
- The public `platform` simulation sets no random seed, so running it again gives different rows. Use the published CSV.
- The master table reports 20,000 rows for `bank` and 30,000 for `diabetes`, fewer than the full datasets. The
  sampling step is not in this repository.
- Per-fold scores were not saved, so no significance test is possible. Comparisons use thresholds based on the
  standard deviation across folds.
- `run_all_models.ps1` lists 13 models. The dissertation reports the first eight.
- Language-model output can vary between Ollama versions, even with the same model tag.
