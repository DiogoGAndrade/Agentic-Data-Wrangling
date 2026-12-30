from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import pandas as pd


ADULT_COLUMNS: List[str] = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def prepare_adult(adult_data_path: Optional[Path], adult_test_path: Optional[Path],
                  out_dir: Path) -> Path:
    if adult_data_path is None and adult_test_path is None:
        raise ValueError("Adult: provide at least --adult-data or --adult-test")
    frames = []
    if adult_data_path is not None:
        df_train = pd.read_csv(
            adult_data_path, header=None, names=ADULT_COLUMNS, sep=",",
            skipinitialspace=True, na_values=["?", " ?"], keep_default_na=True,
        )
        df_train["income"] = df_train["income"].astype(str).str.strip()
        frames.append(df_train)
    if adult_test_path is not None:
        df_test = pd.read_csv(
            adult_test_path, header=None, names=ADULT_COLUMNS, sep=",",
            skipinitialspace=True, na_values=["?", " ?"], keep_default_na=True,
            skiprows=1,
        )
        df_test["income"] = df_test["income"].astype(str).str.strip().str.rstrip(".")
        frames.append(df_test)
    df = pd.concat(frames, ignore_index=True)
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def prepare_diabetes(diabetes_csv_path: Path, out_dir: Path) -> Path:
    df = pd.read_csv(diabetes_csv_path, low_memory=False)
    if "readmitted" in df.columns:
        df["readmitted"] = df["readmitted"].astype(str).str.strip()
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def prepare_student_performance(student_csv_path: Path, out_dir: Path) -> Path:
    df = pd.read_csv(student_csv_path, sep=";")
    if "G3" not in df.columns:
        raise ValueError("Student: expected column 'G3' not found.")
    df["final_result"] = df["G3"].apply(lambda x: "pass" if float(x) >= 10 else "fail")
    df = df.drop(columns=["G3"])
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def prepare_house_prices(train_csv_path: Path, out_dir: Path) -> Path:
    df = pd.read_csv(train_csv_path)
    if "SalePrice" not in df.columns:
        raise ValueError("House Prices: expected column 'SalePrice' not found.")
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


HEART_UCI_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]


def prepare_heart(heart_csv_path: Path, out_dir: Path) -> Path:
    with open(heart_csv_path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
    looks_like_header = any(c.isalpha() for c in first_line.split(",")[0])
    if looks_like_header:
        df = pd.read_csv(heart_csv_path, na_values=["?", "NA"])
    else:
        df = pd.read_csv(heart_csv_path, header=None, names=HEART_UCI_COLUMNS, na_values=["?"])
    if "target" not in df.columns:
        if "num" in df.columns:
            df["target"] = (pd.to_numeric(df["num"], errors="coerce").fillna(0) > 0).astype(int)
            df = df.drop(columns=["num"])
        else:
            raise ValueError("Heart: need 'target' or 'num' column.")
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def prepare_life_expectancy(life_csv_path: Path, out_dir: Path) -> Path:
    """Life Expectancy (WHO/Kaggle) — regression target = life_expectancy.
    2938 rows x 22 columns. Strips trailing whitespace from the target name
    and drops rows where the target itself is missing."""
    df = pd.read_csv(life_csv_path)
    target_candidates = [c for c in df.columns if c.strip().lower() == "life expectancy"]
    if not target_candidates:
        raise ValueError("Life Expectancy: target column 'Life expectancy' not found.")
    target_col = target_candidates[0]
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    if target_col != "life_expectancy":
        df = df.rename(columns={target_col: "life_expectancy"})
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def prepare_bank(bank_csv_path: Path, out_dir: Path) -> Path:
    with open(bank_csv_path, "r", encoding="utf-8") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    df = pd.read_csv(bank_csv_path, sep=sep)
    if "y" not in df.columns:
        raise ValueError("Bank: expected target column 'y' not found.")
    df["y"] = df["y"].astype(str).str.strip()
    _ensure_dir(out_dir)
    out_path = out_dir / "c0_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--adult-data", type=str, default=None)
    parser.add_argument("--adult-test", type=str, default=None)
    parser.add_argument("--diabetes-csv", type=str, default=None)
    parser.add_argument("--student-csv", type=str, default=None)
    parser.add_argument("--house-prices-csv", type=str, default=None)
    parser.add_argument("--heart-csv", type=str, default=None)
    parser.add_argument("--bank-csv", type=str, default=None)
    parser.add_argument("--life-csv", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    exports = root / "data" / "exports"

    if args.adult_data or args.adult_test:
        out = prepare_adult(
            adult_data_path=Path(args.adult_data).resolve() if args.adult_data else None,
            adult_test_path=Path(args.adult_test).resolve() if args.adult_test else None,
            out_dir=exports / "adult",
        )
        print(f"[OK] Adult -> {out}")

    if args.diabetes_csv:
        out = prepare_diabetes(Path(args.diabetes_csv).resolve(), exports / "diabetes")
        print(f"[OK] Diabetes -> {out}")

    if args.student_csv:
        out = prepare_student_performance(Path(args.student_csv).resolve(), exports / "student")
        print(f"[OK] Student -> {out}")

    if args.house_prices_csv:
        out = prepare_house_prices(Path(args.house_prices_csv).resolve(), exports / "house_prices")
        print(f"[OK] House Prices -> {out}")

    if args.heart_csv:
        out = prepare_heart(Path(args.heart_csv).resolve(), exports / "heart")
        print(f"[OK] Heart -> {out}")

    if args.bank_csv:
        out = prepare_bank(Path(args.bank_csv).resolve(), exports / "bank")
        print(f"[OK] Bank -> {out}")

    if args.life_csv:
        out = prepare_life_expectancy(Path(args.life_csv).resolve(), exports / "life_expectancy")
        print(f"[OK] Life Expectancy -> {out}")

    any_arg = (args.adult_data or args.adult_test or args.diabetes_csv or args.student_csv
               or args.house_prices_csv or args.heart_csv or args.bank_csv or args.life_csv)
    if not any_arg:
        print("[INFO] Nothing to do. Provide at least one dataset argument.")


if __name__ == "__main__":
    main()
