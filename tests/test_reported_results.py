"""The headline figures in README.md match the committed result tables in evaluation/results/."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"


def tally(strict: bool) -> tuple[int, int, int]:
    """Win/tie/loss of C4 against C0. Threshold: sigma of C0, plus sigma of C4 when strict."""
    df = pd.read_csv(RESULTS / "PHASE_C_RESULTS_CURATED.csv")
    base = df[df["condition"] == "C0"].set_index(["dataset", "model"])[["mean", "std"]]
    c4 = df[df["condition"].str.startswith("C4_")].join(base, on=["dataset", "model"], rsuffix="_c0")
    delta = c4["mean"] - c4["mean_c0"]
    threshold = c4["std_c0"] + (c4["std"] if strict else 0)
    wins, losses = int((delta > threshold).sum()), int((delta < -threshold).sum())
    return wins, len(c4) - wins - losses, losses


def readme() -> str:
    return " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


def test_hardest_datasets_scorecard():
    for strict, label in ((False, "looser"), (True, "stricter")):
        wins, ties, losses = tally(strict)
        assert f"| Hardest datasets, {label} threshold | {wins} | {ties} | {losses} |" in readme()


def test_held_out_scorecard():
    counts = pd.read_csv(RESULTS / "phase_b_scorecard_primary_corrected.csv")["WTL"].value_counts()
    row = " | ".join(str(int(counts.get(k, 0))) for k in ("WIN", "TIE", "LOSS"))
    assert f"| Held-out datasets | {row} |" in readme()


def test_small_losses_on_adult_are_reported():
    df = pd.read_csv(RESULTS / "MASTER_RESULTS_TABLE.csv")
    adult = df[(df["dataset"] == "adult") & (df["model"] == "logreg")]
    base = adult[adult["condition"] == "C0_raw"].iloc[0]
    c4 = adult[adult["condition"].str.fullmatch(r"C4_.+_logreg")]
    delta = c4["f1_macro"] - base["f1_macro"]
    assert len(c4) == 8 and (delta < -base["f1_macro_std"]).all()
    assert round(delta.max(), 4) == -0.0027 and round(delta.min(), 4) == -0.0028
    assert "eight small losses, one per language model" in readme()
