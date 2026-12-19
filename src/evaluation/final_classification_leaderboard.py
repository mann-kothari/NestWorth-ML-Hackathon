
"""
NestWorth - Final Classification Leaderboard

Combines sklearn and ANN classification results.
Ranks all models using mean ROC-AUC.
"""

import pandas as pd
from pathlib import Path

from src.config import REPORT_DIR


def build_final_leaderboard():

    report_dir = Path(REPORT_DIR)

    sklearn_path = (
        report_dir / "unified_classification_leaderboard.csv"
    )

    ann_path = (
        report_dir / "ann_classification_leaderboard.csv"
    )

    sklearn_results = pd.read_csv(sklearn_path)
    ann_results = pd.read_csv(ann_path)

    # Combine both model families
    leaderboard = pd.concat(
        [sklearn_results, ann_results],
        ignore_index=True
    )

    # Rank by ROC-AUC, then F1
    leaderboard = leaderboard.sort_values(
        by=["roc_auc_mean", "f1_mean"],
        ascending=[False, False]
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    leaderboard["model_family"] = leaderboard[
        "model_name"
    ].apply(
        lambda name: (
            "ANN" if name.startswith("ANN_")
            else "Traditional ML"
        )
    )

    output_path = (
        report_dir / "final_classification_leaderboard.csv"
    )

    leaderboard.to_csv(
        output_path,
        index=False
    )

    print("=" * 75)
    print("NESTWORTH - FINAL CLASSIFICATION LEADERBOARD")
    print("=" * 75)

    print(
        leaderboard[
            [
                "rank",
                "model_name",
                "model_family",
                "roc_auc_mean",
                "roc_auc_std",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
            ]
        ].to_string(index=False)
    )

    print("\nTotal models:", len(leaderboard))
    print("Saved:", output_path)

    return leaderboard


if __name__ == "__main__":
    build_final_leaderboard()
