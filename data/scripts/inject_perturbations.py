"""
Controlled perturbation injection for thesis Section 5.2.3.

Reads c0_raw.csv for each dataset and produces c0_perturbed.csv with
reproducible perturbations:
  - Additional missing values (random masking)
  - Format inconsistencies (case flips, extra whitespace, accent variants)
  - Minor semantic ambiguities (synonym substitution in selected columns)

Perturbations are deterministic given the seed.
Magnitudes are intentionally kept small to remain realistic.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

SEED = 369

# Per-dataset perturbation specs.
# missing_extra_ratio: extra fraction of cells (per affected column) to set NA
# whitespace_ratio: fraction of string cells to which we add stray whitespace
# case_flip_ratio: fraction of string cells in which we randomize case
# synonym_map: per-column mapping of value -> ambiguous synonym
PERTURBATION_SPECS = {
    "adult": {
        "missing_columns": ["workclass", "occupation", "native_country"],
        "missing_extra_ratio": 0.03,
        "string_cols_for_format_noise": ["workclass", "education", "occupation"],
        "whitespace_ratio": 0.04,
        "case_flip_ratio": 0.03,
        "synonym_map": {
            "workclass": {"Private": "private", "Self-emp-not-inc": "selfemp-not-inc"},
        },
    },
    "diabetes": {
        "missing_columns": ["race", "weight", "payer_code", "medical_specialty"],
        "missing_extra_ratio": 0.04,
        "string_cols_for_format_noise": ["race", "gender", "age", "diag_1"],
        "whitespace_ratio": 0.03,
        "case_flip_ratio": 0.02,
        "synonym_map": {
            "gender": {"Female": "female ", "Male": " Male"},
        },
    },
    "student": {
        "missing_columns": ["Mjob", "Fjob", "reason"],
        "missing_extra_ratio": 0.04,
        "string_cols_for_format_noise": ["school", "sex", "address", "Mjob", "Fjob"],
        "whitespace_ratio": 0.05,
        "case_flip_ratio": 0.04,
        "synonym_map": {
            "address": {"U": "u", "R": "r"},
        },
    },
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def inject_missing(df: pd.DataFrame, columns: List[str], ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        n = len(out)
        n_extra = int(round(n * ratio))
        if n_extra <= 0:
            continue
        idx = rng.choice(n, size=n_extra, replace=False)
        out.loc[out.index[idx], c] = np.nan
    return out


def inject_whitespace(df: pd.DataFrame, columns: List[str], ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        s = out[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        non_na_idx = s.dropna().index.to_numpy()
        if len(non_na_idx) == 0:
            continue
        n_pick = int(round(len(non_na_idx) * ratio))
        if n_pick <= 0:
            continue
        chosen = rng.choice(non_na_idx, size=n_pick, replace=False)
        for i in chosen:
            v = str(out.at[i, c])
            mode = rng.integers(0, 3)
            if mode == 0:
                out.at[i, c] = " " + v
            elif mode == 1:
                out.at[i, c] = v + " "
            else:
                out.at[i, c] = v.replace(" ", "  ", 1) if " " in v else v + "\t"
    return out


def inject_case_flip(df: pd.DataFrame, columns: List[str], ratio: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        s = out[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        non_na_idx = s.dropna().index.to_numpy()
        if len(non_na_idx) == 0:
            continue
        n_pick = int(round(len(non_na_idx) * ratio))
        if n_pick <= 0:
            continue
        chosen = rng.choice(non_na_idx, size=n_pick, replace=False)
        for i in chosen:
            v = str(out.at[i, c])
            out.at[i, c] = v.lower() if rng.random() < 0.5 else v.upper()
    return out


def inject_synonyms(df: pd.DataFrame, synonym_map: dict, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in (synonym_map or {}).items():
        if col not in out.columns:
            continue
        for original, replacement in mapping.items():
            mask = out[col].astype(str) == original
            idx = out.index[mask].to_numpy()
            if len(idx) == 0:
                continue
            n_pick = max(1, int(round(len(idx) * 0.30)))
            chosen = rng.choice(idx, size=n_pick, replace=False)
            out.loc[chosen, col] = replacement
    return out


def perturb_dataset(df: pd.DataFrame, spec: dict, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df1 = inject_missing(df, spec.get("missing_columns", []), spec.get("missing_extra_ratio", 0.0), rng)
    df2 = inject_whitespace(df1, spec.get("string_cols_for_format_noise", []), spec.get("whitespace_ratio", 0.0), rng)
    df3 = inject_case_flip(df2, spec.get("string_cols_for_format_noise", []), spec.get("case_flip_ratio", 0.0), rng)
    df4 = inject_synonyms(df3, spec.get("synonym_map", {}), rng)
    return df4


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject controlled perturbations into c0_raw.csv -> c0_perturbed.csv")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dataset", type=str, choices=["adult", "diabetes", "student", "all"], default="all")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    exports = root / "data" / "exports"

    to_run = ["adult", "diabetes", "student"] if args.dataset == "all" else [args.dataset]

    for ds in to_run:
        c0_path = exports / ds / "c0_raw.csv"
        if not c0_path.exists():
            print(f"[SKIP] {ds}: missing {c0_path}")
            continue

        spec = PERTURBATION_SPECS.get(ds)
        if spec is None:
            print(f"[SKIP] {ds}: no perturbation spec defined")
            continue

        df = pd.read_csv(c0_path)
        df_pert = perturb_dataset(df, spec, seed=SEED)

        out_path = exports / ds / "c0_perturbed.csv"
        df_pert.to_csv(out_path, index=False)

        added_na = int(df_pert.isna().sum().sum() - df.isna().sum().sum())
        print(f"[OK] {ds}: {out_path.name}  | extra NAs injected: {added_na}")

    print("\n[DONE] Perturbations written to data/exports/<ds>/c0_perturbed.csv")
    print("Reproducible with seed =", SEED)


if __name__ == "__main__":
    main()
