import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


SEGMENT_CHARTS = {
    "geography_analysis": (
        "Geography",
        "Churn by Geography"
    ),
    "gender_analysis": (
        "Gender",
        "Churn by Gender"
    ),
    "age_group_analysis": (
        "AgeGroup",
        "Churn by Age Group"
    ),
    "balance_group_analysis": (
        "BalanceGroup",
        "Churn by Account Balance"
    ),
    "credit_score_analysis": (
        "CreditScoreGroup",
        "Churn by Credit Score"
    ),
    "tenure_analysis": (
        "Tenure",
        "Churn by Customer Tenure"
    ),
    "product_analysis": (
        "NumOfProducts",
        "Churn by Number of Products"
    ),
    "membership_analysis": (
        "MembershipStatus",
        "Churn by Membership Status"
    ),
    "credit_card_analysis": (
        "CreditCardStatus",
        "Churn by Credit Card Ownership"
    )
}


def read_json(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(str(path))

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def read_report(path, required_columns):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(str(path))

    report = pd.read_csv(path)

    missing = [
        column
        for column in required_columns
        if column not in report.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    return report


def save_figure(fig, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
            facecolor="white"
        )

    finally:

        plt.close(fig)

    print("Chart saved:", output_path.name)

    return str(output_path)


def save_bar_chart(
    data,
    category_column,
    value_column,
    title,
    xlabel,
    output_path,
    percentage=False,
    baseline=None
):

    chart_data = data[
        [category_column, value_column]
    ].copy()

    chart_data[value_column] = pd.to_numeric(
        chart_data[value_column],
        errors="raise"
    )

    values = chart_data[value_column].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():

        raise ValueError(
            f"Invalid values for chart: {title}"
        )

    if (values < 0).any():

        raise ValueError(
            f"Negative values for chart: {title}"
        )

    if percentage and (values > 100).any():

        raise ValueError(
            f"Invalid percentage for chart: {title}"
        )

    chart_data = chart_data.sort_values(
        value_column,
        ascending=True,
        kind="stable"
    )

    categories = (
        chart_data[category_column]
        .astype(str)
        .tolist()
    )

    values = (
        chart_data[value_column]
        .astype(float)
        .tolist()
    )

    fig, ax = plt.subplots(
        figsize=(
            10,
            max(4, len(categories) * 0.55 + 2)
        )
    )

    if not categories:

        ax.text(
            0.5,
            0.5,
            "No matching records",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

        ax.set_axis_off()

        ax.set_title(title)

        return save_figure(
            fig,
            output_path
        )

    if baseline is not None:

        colors = [
            "#DC5268" if value > baseline
            else "#16836B"
            for value in values
        ]

    else:

        colors = "#4788C7"

    bars = ax.barh(
        categories,
        values,
        color=colors
    )

    if percentage:

        labels = [
            f"{value:.2f}%"
            for value in values
        ]

        ax.set_xlim(0, 115)

        ax.set_xticks(
            [0, 20, 40, 60, 80, 100]
        )

    else:

        labels = [
            f"{value:,.2f}"
            if not value.is_integer()
            else f"{value:,.0f}"
            for value in values
        ]

        maximum = max(values)

        ax.set_xlim(
            0,
            maximum * 1.25 if maximum > 0 else 1
        )

    ax.bar_label(
        bars,
        labels=labels,
        padding=4,
        fontsize=9
    )

    if baseline is not None:

        ax.axvline(
            baseline,
            color="#444444",
            linestyle="--",
            linewidth=1.5,
            label=f"Overall churn: {baseline:.2f}%"
        )

        ax.legend(loc="lower right")

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(xlabel)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    return save_figure(
        fig,
        output_path
    )


def save_retention_chart(kpis, output_path):

    churned = int(
        kpis["churned_customers"]
    )

    retained = int(
        kpis["retained_customers"]
    )

    total = int(
        kpis["total_customers"]
    )

    if (
        total <= 0
        or churned < 0
        or retained < 0
        or churned + retained != total
    ):

        raise ValueError(
            "Invalid customer counts"
        )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.pie(
        [retained, churned],
        labels=["Retained", "Churned"],
        colors=["#16836B", "#DC5268"],
        autopct="%1.2f%%",
        startangle=90,
        pctdistance=0.8,
        wedgeprops={
            "width": 0.4,
            "edgecolor": "white"
        }
    )

    ax.text(
        0,
        0.05,
        f"{total:,}",
        ha="center",
        fontsize=24,
        fontweight="bold"
    )

    ax.text(
        0,
        -0.13,
        "Total Customers",
        ha="center",
        fontsize=11
    )

    ax.set_title(
        "Customer Churn and Retention",
        fontweight="bold"
    )

    return save_figure(
        fig,
        output_path
    )


def run_banking_visualizations(
    outputs_root="outputs",
    output_dir=None
):

    print("\n===== BANKING VISUALIZATIONS =====")

    outputs_root = Path(outputs_root)

    if output_dir is None:

        output_dir = (
            outputs_root / "banking_visualizations"
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    analytics_dir = (
        outputs_root / "banking_analytics"
    )

    risk_dir = (
        outputs_root / "risk_analysis"
    )

    cluster_dir = (
        outputs_root / "customer_segmentation"
    )

    sql_dir = (
        outputs_root / "sql_analytics"
    )

    insights_dir = (
        outputs_root / "business_insights"
    )

    kpis = read_json(
        analytics_dir / "banking_kpis.json"
    )

    baseline = float(
        kpis["churn_rate"]
    )

    if not 0 <= baseline <= 100:

        raise ValueError(
            "Invalid overall churn rate"
        )

    charts = {}

    charts["retention"] = save_retention_chart(
        kpis,
        output_dir / "customer_retention.png"
    )

    for name, settings in SEGMENT_CHARTS.items():

        category, title = settings

        report = read_report(
            analytics_dir / f"{name}.csv",
            [
                category,
                "Churn_Rate",
                "Total_Customers"
            ]
        )

        report["Chart_Label"] = (
            report[category].astype(str)
            + " (n="
            + report["Total_Customers"].astype(str)
            + ")"
        )

        if name in [
            "gender_analysis",
            "age_group_analysis"
        ]:

            title += " - Fairness Review"

        charts[name] = save_bar_chart(
            data=report,
            category_column="Chart_Label",
            value_column="Churn_Rate",
            title=title,
            xlabel="Historical Churn Rate (%)",
            output_path=output_dir / f"{name}.png",
            percentage=True,
            baseline=baseline
        )

    risk = read_report(
        risk_dir / "risk_distribution.csv",
        ["Risk_Level", "Total_Customers"]
    )

    risk_summary = read_json(
        risk_dir / "risk_summary.json"
    )

    risk_title = (
        "Customer Risk Distribution"
    )

    if risk_summary.get("historical_demo"):

        risk_title += " - Historical Demo"

    charts["risk_distribution"] = save_bar_chart(
        data=risk,
        category_column="Risk_Level",
        value_column="Total_Customers",
        title=risk_title,
        xlabel="Number of Customers",
        output_path=output_dir / "risk_distribution.png"
    )

    profiles = read_report(
        cluster_dir / "cluster_profiles.csv",
        [
            "Cluster",
            "Average_Balance",
            "Churn_Rate"
        ]
    )

    profiles["Cluster_Label"] = (
        "Cluster "
        + profiles["Cluster"].astype(str)
    )

    charts["cluster_balance"] = save_bar_chart(
        data=profiles,
        category_column="Cluster_Label",
        value_column="Average_Balance",
        title="Average Account Balance by Cluster",
        xlabel="Average Recorded Balance",
        output_path=output_dir / "cluster_balance.png"
    )

    charts["cluster_churn"] = save_bar_chart(
        data=profiles,
        category_column="Cluster_Label",
        value_column="Churn_Rate",
        title="Historical Churn by Customer Cluster",
        xlabel="Churn Rate (%)",
        output_path=output_dir / "cluster_churn.png",
        percentage=True,
        baseline=baseline
    )

    sql_report = read_report(
        sql_dir / "above_average_churn.csv",
        [
            "Geography",
            "NumOfProducts",
            "Churn_Rate",
            "Total_Customers"
        ]
    )

    sql_report["Segment"] = (
        sql_report["Geography"].astype(str)
        + " - "
        + sql_report["NumOfProducts"].astype(str)
        + " products (n="
        + sql_report["Total_Customers"].astype(str)
        + ")"
    )

    charts["sql_churn_segments"] = save_bar_chart(
        data=sql_report,
        category_column="Segment",
        value_column="Churn_Rate",
        title="Above-Average Churn Segments - MySQL",
        xlabel="Historical Churn Rate (%)",
        output_path=output_dir / "sql_churn_segments.png",
        percentage=True,
        baseline=baseline
    )

    insights = read_report(
        insights_dir / "business_insights.csv",
        ["priority"]
    )

    priorities = (
        insights["priority"]
        .value_counts()
        .rename_axis("Priority")
        .reset_index(name="Total_Insights")
    )

    charts["business_priorities"] = save_bar_chart(
        data=priorities,
        category_column="Priority",
        value_column="Total_Insights",
        title="Business Insights by Investigation Priority",
        xlabel="Number of Insights",
        output_path=output_dir / "business_priorities.png"
    )

    summary = {
        "status": "completed",

        "total_charts": len(charts),

        "overall_churn_rate": baseline,

        "model_retrained": False,

        "risk_historical_demo": bool(
            risk_summary.get("historical_demo")
        ),

        "charts": {
            name: Path(path).name
            for name, path in charts.items()
        }
    }

    with (
        output_dir / "visualization_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n===== VISUALIZATION SUMMARY =====")

    print("Total Charts:", len(charts))

    print("Charts Directory:", output_dir)

    print("Visualizations completed!")

    return {
        "status": "completed",

        "charts": charts,

        "summary": summary,

        "output_directory": str(output_dir)
    }


if __name__ == "__main__":

    run_banking_visualizations()