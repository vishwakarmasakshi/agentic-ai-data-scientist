import json
import numpy as np
import pandas as pd

from pathlib import Path


REQUIRED_COLUMNS = [
    "CustomerId",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited"
]


def validate_banking_data(df):

    if not isinstance(df, pd.DataFrame):

        raise TypeError("Input must be a DataFrame")

    if df.empty:

        raise ValueError("Banking dataset is empty")

    if df.columns.has_duplicates:

        raise ValueError("Duplicate column names")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df.copy()

    numerical_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in [
            "CustomerId",
            "Geography",
            "Gender"
        ]
    ]

    for column in numerical_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

        if not np.isfinite(
            data[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Missing or infinite values in {column}"
            )

    if data[REQUIRED_COLUMNS].isna().any().any():

        raise ValueError(
            "Missing values found in required columns"
        )

    if data["CustomerId"].duplicated().any():

        raise ValueError(
            "Duplicate customer IDs detected"
        )

    for column in [
        "Exited",
        "HasCrCard",
        "IsActiveMember"
    ]:

        if not data[column].isin([0, 1]).all():

            raise ValueError(
                f"{column} must contain only 0 and 1"
            )

    if (data["Age"] <= 0).any():

        raise ValueError("Invalid customer age")

    if (data["Tenure"] < 0).any():

        raise ValueError("Invalid customer tenure")

    if (data["NumOfProducts"] < 0).any():

        raise ValueError("Invalid number of products")

    return data


def calculate_banking_kpis(df):

    total_customers = len(df)

    churned_customers = int(
        df["Exited"].sum()
    )

    retained_customers = (
        total_customers - churned_customers
    )

    active_customers = int(
        df["IsActiveMember"].sum()
    )

    total_balance = float(
        df["Balance"].sum()
    )

    churned_balance = float(
        df.loc[
            df["Exited"] == 1,
            "Balance"
        ].sum()
    )

    retained_balance = float(
        df.loc[
            df["Exited"] == 0,
            "Balance"
        ].sum()
    )

    kpis = {
        "total_customers": total_customers,

        "churned_customers": churned_customers,

        "retained_customers": retained_customers,

        "churn_rate": round(
            churned_customers / total_customers * 100,
            2
        ),

        "retention_rate": round(
            retained_customers / total_customers * 100,
            2
        ),

        "active_customers": active_customers,

        "inactive_customers":
            total_customers - active_customers,

        "active_customer_rate": round(
            active_customers / total_customers * 100,
            2
        ),

        "total_account_balance": round(
            total_balance,
            2
        ),

        "churned_customer_balance": round(
            churned_balance,
            2
        ),

        "retained_customer_balance": round(
            retained_balance,
            2
        ),

        "average_account_balance": round(
            float(df["Balance"].mean()),
            2
        ),

        "average_credit_score": round(
            float(df["CreditScore"].mean()),
            2
        ),

        "average_customer_age": round(
            float(df["Age"].mean()),
            2
        ),

        "average_estimated_salary": round(
            float(df["EstimatedSalary"].mean()),
            2
        ),

        "average_tenure": round(
            float(df["Tenure"].mean()),
            2
        )
    }

    return kpis


def create_customer_groups(df):

    data = df.copy()

    data["AgeGroup"] = pd.cut(
        data["Age"],
        bins=[0, 30, 40, 50, 60, np.inf],
        labels=[
            "Under 30",
            "30-39",
            "40-49",
            "50-59",
            "60 and above"
        ],
        right=False
    )

    data["BalanceGroup"] = pd.cut(
        data["Balance"],
        bins=[
            -np.inf,
            0,
            50000,
            100000,
            150000,
            np.inf
        ],
        labels=[
            "Zero or negative",
            "Above 0 to 50K",
            "Above 50K to 100K",
            "Above 100K to 150K",
            "Above 150K"
        ]
    )

    data["CreditScoreGroup"] = pd.cut(
        data["CreditScore"],
        bins=[
            -np.inf,
            580,
            670,
            740,
            800,
            np.inf
        ],
        labels=[
            "Below 580",
            "580-669",
            "670-739",
            "740-799",
            "800 and above"
        ],
        right=False
    )

    data["MembershipStatus"] = (
        data["IsActiveMember"].map({
            1: "Active",
            0: "Inactive"
        })
    )

    data["CreditCardStatus"] = (
        data["HasCrCard"].map({
            1: "Credit Card Holder",
            0: "No Credit Card"
        })
    )

    return data


def analyze_customer_segment(
    df,
    group_column,
    minimum_segment_size=30
):

    if minimum_segment_size < 1:

        raise ValueError(
            "Minimum segment size must be positive"
        )

    data = df.assign(
        ChurnedBalance=df["Balance"] * df["Exited"]
    )

    segment_report = (
        data.groupby(
            group_column,
            observed=True,
            dropna=False
        )
        .agg(
            Total_Customers=("Exited", "size"),

            Churned_Customers=("Exited", "sum"),

            Total_Balance=("Balance", "sum"),

            Churned_Balance=("ChurnedBalance", "sum"),

            Average_Balance=("Balance", "mean"),

            Average_Credit_Score=("CreditScore", "mean"),

            Average_Age=("Age", "mean")
        )
        .reset_index()
    )

    segment_report["Retained_Customers"] = (
        segment_report["Total_Customers"]
        - segment_report["Churned_Customers"]
    )

    segment_report["Churn_Rate"] = (
        segment_report["Churned_Customers"]
        / segment_report["Total_Customers"]
        * 100
    )

    segment_report["Retention_Rate"] = (
        100 - segment_report["Churn_Rate"]
    )

    overall_churn_rate = (
        df["Exited"].mean() * 100
    )

    segment_report["Churn_Rate_Difference_PP"] = (
        segment_report["Churn_Rate"]
        - overall_churn_rate
    )

    segment_report["Small_Segment"] = (
        segment_report["Total_Customers"]
        < minimum_segment_size
    )

    segment_report = segment_report[
        [
            group_column,
            "Total_Customers",
            "Churned_Customers",
            "Retained_Customers",
            "Churn_Rate",
            "Retention_Rate",
            "Churn_Rate_Difference_PP",
            "Total_Balance",
            "Churned_Balance",
            "Average_Balance",
            "Average_Credit_Score",
            "Average_Age",
            "Small_Segment"
        ]
    ]

    segment_report = segment_report.sort_values(
        "Churn_Rate",
        ascending=False
    )

    return segment_report.round(2).reset_index(
        drop=True
    )


def run_banking_analytics(
    df,
    output_dir="outputs/banking_analytics",
    minimum_segment_size=30
):

    print("\n===== BANKING CUSTOMER ANALYTICS =====")

    data = validate_banking_data(df)

    print("Banking data validation: PASSED")

    kpis = calculate_banking_kpis(data)

    data = create_customer_groups(data)

    analysis_columns = {
        "geography_analysis": "Geography",
        "gender_analysis": "Gender",
        "age_group_analysis": "AgeGroup",
        "balance_group_analysis": "BalanceGroup",
        "credit_score_analysis": "CreditScoreGroup",
        "tenure_analysis": "Tenure",
        "product_analysis": "NumOfProducts",
        "membership_analysis": "MembershipStatus",
        "credit_card_analysis": "CreditCardStatus"
    }

    reports = {}

    for report_name, group_column in (
        analysis_columns.items()
    ):

        reports[report_name] = (
            analyze_customer_segment(
                data,
                group_column,
                minimum_segment_size
            )
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with (output_dir / "banking_kpis.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            kpis,
            file,
            indent=4,
            allow_nan=False
        )

    pd.DataFrame(
        list(kpis.items()),
        columns=["KPI", "Value"]
    ).to_csv(
        output_dir / "banking_kpis.csv",
        index=False
    )

    for report_name, report in reports.items():

        report.to_csv(
            output_dir / f"{report_name}.csv",
            index=False
        )

    print("\n===== BANKING KPIs =====")

    for key, value in kpis.items():

        print(f"{key}: {value}")

    for report_name, report in reports.items():

        print(
            "\n=====",
            report_name.upper(),
            "====="
        )

        print(
            report.iloc[:, :7].to_string(
                index=False
            )
        )

    print("\nReports Saved:", output_dir)

    return {
        "status": "completed",
        "kpis": kpis,
        "reports": reports,
        "output_directory": str(output_dir)
    }