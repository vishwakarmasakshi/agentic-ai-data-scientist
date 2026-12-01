import json
import numpy as np
import pandas as pd

from pathlib import Path

from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)


def validate_risk_inputs(
    df,
    feature_columns,
    medium_threshold,
    high_threshold
):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if df.empty:
        raise ValueError("Customer dataset is empty")

    if df.columns.has_duplicates:
        raise ValueError("Duplicate column names")

    if not 0 < medium_threshold < high_threshold < 1:
        raise ValueError("Invalid risk thresholds")

    required_columns = list(
        dict.fromkeys(
            ["CustomerId"] + list(feature_columns)
        )
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["CustomerId"].isna().any():
        raise ValueError("Missing customer IDs")

    if df["CustomerId"].duplicated().any():
        raise ValueError("Duplicate customer IDs")


def assign_risk_levels(
    probabilities,
    medium_threshold=0.25,
    high_threshold=0.50
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if not 0 < medium_threshold < high_threshold < 1:
        raise ValueError("Invalid risk thresholds")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values")

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1"
        )

    risk_levels = np.select(
        [
            probabilities >= high_threshold,
            probabilities >= medium_threshold
        ],
        [
            "High",
            "Medium"
        ],
        default="Low"
    )

    return risk_levels


def score_customer_risk(
    df,
    model_path,
    medium_threshold=0.25,
    high_threshold=0.50
):

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(str(model_path))

    bundle = load_supervised_model(model_path)

    if bundle["problem_type"] != "binary_classification":
        raise ValueError(
            "Banking risk analysis requires binary classification"
        )

    labels = list(bundle["class_labels"])

    if len(labels) != 2 or labels[1] != 1:
        raise ValueError(
            "Positive class must represent customer churn"
        )

    feature_columns = list(
        bundle["feature_columns"]
    )

    if "Exited" in feature_columns:
        raise ValueError(
            "Target leakage detected in model features"
        )

    validate_risk_inputs(
        df,
        feature_columns,
        medium_threshold,
        high_threshold
    )

    data = df.reset_index(drop=True).copy()

    X = data.loc[:, feature_columns]

    predictions = predict_supervised(
        bundle,
        X
    )

    probabilities = predictions[
        "Positive_Class_Score"
    ].to_numpy(dtype=float)

    if len(probabilities) != len(data):
        raise ValueError(
            "Prediction count mismatch"
        )

    risk_levels = assign_risk_levels(
        probabilities,
        medium_threshold,
        high_threshold
    )

    risk_report = pd.DataFrame({
        "CustomerId":
            data["CustomerId"].to_numpy(),

        "Churn_Probability":
            probabilities,

        "Risk_Level":
            risk_levels
    })

    risk_report = risk_report.sort_values(
        "Churn_Probability",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    risk_report.insert(
        0,
        "Risk_Rank",
        np.arange(1, len(risk_report) + 1)
    )

    return risk_report


def calculate_risk_summary(risk_report):

    total = len(risk_report)

    if total == 0:
        raise ValueError("Risk report is empty")

    counts = risk_report[
        "Risk_Level"
    ].value_counts()

    high = int(counts.get("High", 0))

    medium = int(counts.get("Medium", 0))

    low = int(counts.get("Low", 0))

    summary = {
        "total_scored_customers": total,

        "high_risk_customers": high,

        "medium_risk_customers": medium,

        "low_risk_customers": low,

        "high_risk_percentage":
            round(high / total * 100, 2),

        "medium_risk_percentage":
            round(medium / total * 100, 2),

        "low_risk_percentage":
            round(low / total * 100, 2),

        "average_churn_probability":
            round(
                float(
                    risk_report[
                        "Churn_Probability"
                    ].mean()
                ),
                6
            )
    }

    return summary


def generate_risk_distribution(risk_report):

    distribution = (
        risk_report.groupby("Risk_Level")
        .agg(
            Total_Customers=(
                "CustomerId",
                "size"
            ),

            Average_Churn_Probability=(
                "Churn_Probability",
                "mean"
            ),

            Maximum_Churn_Probability=(
                "Churn_Probability",
                "max"
            )
        )
        .reindex(["High", "Medium", "Low"])
    )

    distribution["Total_Customers"] = (
        distribution["Total_Customers"]
        .fillna(0)
        .astype(int)
    )

    distribution["Customer_Percentage"] = (
        distribution["Total_Customers"]
        / len(risk_report)
        * 100
    )

    return distribution.reset_index().round(4)


def run_risk_analysis(
    df,
    model_path,
    output_dir="outputs/risk_analysis",
    medium_threshold=0.25,
    high_threshold=0.50,
    historical_demo=True
):

    print("\n===== BANKING CUSTOMER RISK ANALYSIS =====")

    if historical_demo:

        if "Exited" not in df.columns:
            raise ValueError(
                "Historical demo requires Exited column"
            )

        if not df["Exited"].isin([0, 1]).all():
            raise ValueError("Invalid Exited values")

        customers = df.loc[
            df["Exited"] == 0
        ].copy()

        print("Mode: Historical demonstration")

        print(
            "Scoring historically retained customers only"
        )

    else:

        customers = df.copy()

        print("Mode: New customer scoring")

    print("Customers to score:", len(customers))

    risk_report = score_customer_risk(
        df=customers,
        model_path=model_path,
        medium_threshold=medium_threshold,
        high_threshold=high_threshold
    )

    summary = calculate_risk_summary(
        risk_report
    )

    summary.update({
        "medium_risk_threshold": medium_threshold,

        "high_risk_threshold": high_threshold,

        "historical_demo": historical_demo,

        "model_path": str(model_path)
    })

    distribution = generate_risk_distribution(
        risk_report
    )

    high_risk_customers = risk_report.loc[
        risk_report["Risk_Level"] == "High"
    ].copy()

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    risk_report.to_csv(
        output_dir / "customer_risk_scores.csv",
        index=False
    )

    high_risk_customers.to_csv(
        output_dir / "high_risk_customers.csv",
        index=False
    )

    distribution.to_csv(
        output_dir / "risk_distribution.csv",
        index=False
    )

    risk_report.head(20).to_csv(
        output_dir / "top_20_risk_customers.csv",
        index=False
    )

    with (output_dir / "risk_summary.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n===== RISK SUMMARY =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\n===== RISK DISTRIBUTION =====")

    print(
        distribution.to_string(index=False)
    )

    print("\n===== TOP 10 RISK SCORES =====")

    print(
        risk_report.head(10)
        .round(6)
        .to_string(index=False)
    )

    if historical_demo:

        print(
            "\nCaution: These are historical demonstration "
            "scores, not verified future churn predictions."
        )

    print(
        "\nRisk thresholds require business validation."
    )

    print("Reports Saved:", output_dir)

    return {
        "status": "completed",

        "summary": summary,

        "risk_report": risk_report,

        "distribution": distribution,

        "high_risk_customers": high_risk_customers,

        "output_directory": str(output_dir)
    }