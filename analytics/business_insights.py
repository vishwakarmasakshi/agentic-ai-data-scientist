import json
import pandas as pd

from pathlib import Path


SEGMENT_DEFINITIONS = {
    "geography_analysis": {
        "column": "Geography",
        "recommendation": (
            "Investigate regional service quality, "
            "customer feedback and local competition."
        )
    },

    "gender_analysis": {
        "column": "Gender",
        "recommendation": (
            "Audit service accessibility and fairness. "
            "Do not use gender for discriminatory targeting."
        )
    },

    "age_group_analysis": {
        "column": "AgeGroup",
        "recommendation": (
            "Investigate differences in customer experience "
            "and accessibility across age groups."
        )
    },

    "balance_group_analysis": {
        "column": "BalanceGroup",
        "recommendation": (
            "Review account services, fees and "
            "customer satisfaction across balance groups."
        )
    },

    "credit_score_analysis": {
        "column": "CreditScoreGroup",
        "recommendation": (
            "Review customer experience and service "
            "accessibility across credit score groups."
        )
    },

    "tenure_analysis": {
        "column": "Tenure",
        "recommendation": (
            "Review customer onboarding and "
            "long-term loyalty programs."
        )
    },

    "product_analysis": {
        "column": "NumOfProducts",
        "recommendation": (
            "Investigate product combinations, fees "
            "and customer satisfaction."
        )
    },

    "membership_analysis": {
        "column": "MembershipStatus",
        "recommendation": (
            "Test customer engagement and "
            "reactivation campaigns."
        )
    },

    "credit_card_analysis": {
        "column": "CreditCardStatus",
        "recommendation": (
            "Review credit card service experience "
            "and customer benefits."
        )
    }
}


def load_analytics_reports(
    analytics_dir="outputs/banking_analytics"
):

    analytics_dir = Path(analytics_dir)

    kpi_path = analytics_dir / "banking_kpis.json"

    if not kpi_path.is_file():
        raise FileNotFoundError(str(kpi_path))

    with kpi_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        kpis = json.load(file)

    reports = {}

    for report_name in SEGMENT_DEFINITIONS:

        report_path = (
            analytics_dir / f"{report_name}.csv"
        )

        if not report_path.is_file():
            raise FileNotFoundError(str(report_path))

        reports[report_name] = pd.read_csv(
            report_path
        )

    return kpis, reports


def classify_priority(
    difference_pp,
    churned_customers,
    total_customers,
    minimum_difference=5.0
):

    if total_customers < 100:

        return "Investigation"

    if (
        difference_pp >= 10
        and churned_customers >= 100
    ):

        return "High"

    if difference_pp >= minimum_difference:

        return "Medium"

    return "Monitor"


def generate_segment_insights(
    kpis,
    reports,
    minimum_segment_size=30,
    minimum_difference=5.0
):

    if minimum_segment_size < 1:
        raise ValueError("Invalid minimum segment size")

    if not 0 < minimum_difference <= 100:
        raise ValueError("Invalid churn rate difference")

    total_customers = int(
        kpis["total_customers"]
    )

    churned_customers = int(
        kpis["churned_customers"]
    )

    if (
        total_customers <= 0
        or not 0 <= churned_customers <= total_customers
    ):
        raise ValueError("Invalid customer counts")

    overall_churn_rate = (
        churned_customers
        / total_customers
        * 100
    )

    insights = []

    for report_name, definition in (
        SEGMENT_DEFINITIONS.items()
    ):

        report = reports[report_name]

        group_column = definition["column"]

        required_columns = [
            group_column,
            "Total_Customers",
            "Churned_Customers"
        ]

        for column in required_columns:

            if column not in report.columns:

                raise ValueError(
                    f"Missing column: {column}"
                )

        if report["Total_Customers"].sum() != total_customers:

            raise ValueError(
                f"Customer count mismatch: {report_name}"
            )

        if report["Churned_Customers"].sum() != churned_customers:

            raise ValueError(
                f"Churn count mismatch: {report_name}"
            )

        if (
            (report["Total_Customers"] <= 0).any()
            or (report["Churned_Customers"] < 0).any()
            or (
                report["Churned_Customers"]
                > report["Total_Customers"]
            ).any()
        ):

            raise ValueError(
                f"Invalid segment counts: {report_name}"
            )

        for _, row in report.iterrows():

            total = int(row["Total_Customers"])

            churned = int(row["Churned_Customers"])

            if total < minimum_segment_size:
                continue

            churn_rate = churned / total * 100

            difference = (
                churn_rate - overall_churn_rate
            )

            if difference < minimum_difference:
                continue

            segment = str(row[group_column])

            priority = classify_priority(
                difference_pp=difference,
                churned_customers=churned,
                total_customers=total,
                minimum_difference=minimum_difference
            )

            recommendation = definition[
                "recommendation"
            ]

            if report_name in [
                "gender_analysis",
                "age_group_analysis"
            ]:

                priority = "Fairness review"

            share_of_churn = (
                churned / churned_customers * 100
                if churned_customers > 0
                else 0
            )

            insight = {
                "analysis": report_name,

                "segment": segment,

                "total_customers": total,

                "churned_customers": churned,

                "churn_rate": round(
                    churn_rate, 2
                ),

                "overall_churn_rate": round(
                    overall_churn_rate, 2
                ),

                "difference_pp": round(
                    difference, 2
                ),

                "share_of_total_churn": round(
                    share_of_churn, 2
                ),

                "priority": priority,

                "finding": (
                    f"{group_column} = {segment} has "
                    f"a churn rate of {churn_rate:.2f}%, "
                    f"which is {difference:.2f} percentage "
                    f"points above the overall churn rate."
                ),

                "recommendation": recommendation,

                "caution": (
                    "Small segment; investigate before acting."
                    if total < 100
                    else "Descriptive association, not causation."
                )
            }

            insights.append(insight)

    insights.sort(
        key=lambda item: (
            item["churned_customers"],
            item["difference_pp"]
        ),
        reverse=True
    )

    return insights


def generate_business_summary(kpis):

    total = kpis["total_customers"]

    churned = kpis["churned_customers"]

    retained = kpis["retained_customers"]

    churn_rate = kpis["churn_rate"]

    retention_rate = kpis["retention_rate"]

    balance = kpis["total_account_balance"]

    churned_balance = kpis[
        "churned_customer_balance"
    ]

    balance_share = (
        churned_balance / balance * 100
        if balance > 0
        else None
    )

    summary = {
        "total_customers": total,

        "churned_customers": churned,

        "retained_customers": retained,

        "churn_rate": churn_rate,

        "retention_rate": retention_rate,

        "churned_customer_balance": churned_balance,

        "churned_balance_share": (
            round(balance_share, 2)
            if balance_share is not None
            else None
        ),

        "summary": (
            f"Out of {total:,} customers, "
            f"{churned:,} have churned and "
            f"{retained:,} have been retained. "
            f"The observed churn rate is {churn_rate:.2f}%."
        )
    }

    return summary


def generate_business_report(
    summary,
    insights,
    output_dir
):

    output_dir = Path(output_dir)

    lines = [
        "# Banking Customer Analytics",
        "",
        "## Executive Summary",
        "",
        summary["summary"],
        "",
        "## Key Performance Indicators",
        "",
        "| KPI | Value |",
        "|---|---|",
        f"| Total Customers | {summary['total_customers']:,} |",
        f"| Churned Customers | {summary['churned_customers']:,} |",
        f"| Retained Customers | {summary['retained_customers']:,} |",
        f"| Churn Rate | {summary['churn_rate']}% |",
        f"| Retention Rate | {summary['retention_rate']}% |",
        "",
        "## Financial Exposure",
        "",
        f"Recorded balance associated with churned customers: "
        f"{summary['churned_customer_balance']:,.2f}",
        ""
    ]

    balance_share = summary[
        "churned_balance_share"
    ]

    if balance_share is not None:

        lines.append(
            f"This represents {balance_share:.2f}% "
            "of the total recorded account balance."
        )

    lines.extend([
        "",
        "This amount does not represent confirmed financial loss.",
        "",
        "## Segment-Level Findings",
        ""
    ])

    if not insights:

        lines.append(
            "No segments exceeded the configured screening thresholds."
        )

    for index, insight in enumerate(
        insights,
        start=1
    ):

        lines.extend([
            f"### Insight {index}: "
            f"{insight['analysis']} - {insight['segment']}",
            "",
            f"Priority: {insight['priority']}",
            "",
            f"Finding: {insight['finding']}",
            "",
            f"Customers: {insight['total_customers']}",
            "",
            f"Churned Customers: {insight['churned_customers']}",
            "",
            f"Recommendation: {insight['recommendation']}",
            "",
            f"Caution: {insight['caution']}",
            ""
        ])

    lines.extend([
        "## Limitations",
        "",
        "- Observed churn rates are historical descriptions.",
        "- Segment-level relationships do not establish causation.",
        "- The same customer may appear in multiple segment analyses.",
        "- Churn counts across different analyses must not be added together.",
        "- Priority thresholds are heuristic, not statistical significance tests.",
        "- Demographic findings should support fairness reviews.",
        "- Validate recommendations before business implementation.",
        "- Recorded balances are not confirmed revenue losses."
    ])

    report_path = output_dir / "business_report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return report_path


def run_business_insights(
    analytics_dir="outputs/banking_analytics",
    output_dir="outputs/business_insights",
    minimum_segment_size=30,
    minimum_difference=5.0
):

    print("\n===== AUTOMATED BUSINESS INSIGHTS =====")

    kpis, reports = load_analytics_reports(
        analytics_dir
    )

    summary = generate_business_summary(
        kpis
    )

    insights = generate_segment_insights(
        kpis=kpis,
        reports=reports,
        minimum_segment_size=minimum_segment_size,
        minimum_difference=minimum_difference
    )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with (output_dir / "business_summary.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    with (output_dir / "business_insights.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            insights,
            file,
            indent=4,
            allow_nan=False
        )

    columns = [
        "analysis",
        "segment",
        "total_customers",
        "churned_customers",
        "churn_rate",
        "overall_churn_rate",
        "difference_pp",
        "share_of_total_churn",
        "priority",
        "finding",
        "recommendation",
        "caution"
    ]

    insights_df = pd.DataFrame(
        insights,
        columns=columns
    )

    insights_df.to_csv(
        output_dir / "business_insights.csv",
        index=False
    )

    report_path = generate_business_report(
        summary,
        insights,
        output_dir
    )

    print("\n===== EXECUTIVE SUMMARY =====")

    print(summary["summary"])

    print("\n===== GENERATED INSIGHTS =====")

    for index, insight in enumerate(
        insights,
        start=1
    ):

        print(
            f"\nInsight {index}: "
            f"{insight['segment']}"
        )

        print("Priority:", insight["priority"])

        print("Finding:", insight["finding"])

        print(
            "Recommendation:",
            insight["recommendation"]
        )

        print("Caution:", insight["caution"])

    print("\nTotal Insights:", len(insights))

    print("Business Report:", report_path)

    return {
        "status": "completed",

        "summary": summary,

        "insights": insights,

        "insights_dataframe": insights_df,

        "report_path": str(report_path),

        "output_directory": str(output_dir)
    }