import json
import numpy as np
import pandas as pd

from pathlib import Path

from analytics.banking_analytics import (
    validate_banking_data
)

from core.clustering_prediction import (
    load_clustering_model,
    predict_clusters
)


def assign_customer_clusters(
    df,
    model_path,
    batch_size=1000
):

    data = validate_banking_data(df)

    data = data.reset_index(drop=True)

    pipeline = load_clustering_model(
        model_path
    )

    feature_columns = list(
        pipeline.feature_names_in_
    )

    excluded_features = {
        "Exited",
        "CustomerId",
        "RowNumber",
        "Surname",
        "Cluster"
    }

    invalid_features = (
        excluded_features.intersection(
            feature_columns
        )
    )

    if invalid_features:

        raise ValueError(
            f"Invalid clustering features: "
            f"{sorted(invalid_features)}"
        )

    missing_features = [
        column
        for column in feature_columns
        if column not in data.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X = data.loc[:, feature_columns]

    labels = predict_clusters(
        pipeline=pipeline,
        X=X,
        batch_size=batch_size
    )

    if len(labels) != len(data):

        raise ValueError(
            "Cluster assignment count mismatch"
        )

    if not labels.index.equals(data.index):

        raise ValueError(
            "Cluster assignment index mismatch"
        )

    if labels.isna().any():

        raise ValueError(
            "Missing cluster labels"
        )

    data["Cluster"] = labels

    return data


def calculate_cluster_profiles(df):

    data = df.assign(
        ChurnedBalance=df["Balance"] * df["Exited"]
    )

    profiles = (
        data.groupby("Cluster")
        .agg(
            Total_Customers=("CustomerId", "size"),

            Churned_Customers=("Exited", "sum"),

            Average_Age=("Age", "mean"),

            Average_Credit_Score=("CreditScore", "mean"),

            Average_Balance=("Balance", "mean"),

            Total_Balance=("Balance", "sum"),

            Churned_Balance=("ChurnedBalance", "sum"),

            Average_Tenure=("Tenure", "mean"),

            Average_Products=("NumOfProducts", "mean"),

            Average_Salary=("EstimatedSalary", "mean"),

            Active_Member_Rate=("IsActiveMember", "mean"),

            Credit_Card_Rate=("HasCrCard", "mean")
        )
        .reset_index()
    )

    profiles["Retained_Customers"] = (
        profiles["Total_Customers"]
        - profiles["Churned_Customers"]
    )

    profiles["Customer_Percentage"] = (
        profiles["Total_Customers"]
        / len(data)
        * 100
    )

    profiles["Churn_Rate"] = (
        profiles["Churned_Customers"]
        / profiles["Total_Customers"]
        * 100
    )

    profiles["Retention_Rate"] = (
        100 - profiles["Churn_Rate"]
    )

    profiles["Active_Member_Rate"] *= 100

    profiles["Credit_Card_Rate"] *= 100

    overall_churn_rate = (
        data["Exited"].mean() * 100
    )

    profiles["Churn_Difference_PP"] = (
        profiles["Churn_Rate"]
        - overall_churn_rate
    )

    return profiles.round(2)


def analyze_cluster_categories(
    df,
    column
):

    report = (
        df.groupby(
            ["Cluster", column],
            observed=True
        )
        .agg(
            Customers=("CustomerId", "size"),

            Churned_Customers=("Exited", "sum")
        )
        .reset_index()
    )

    cluster_totals = (
        report.groupby("Cluster")["Customers"]
        .transform("sum")
    )

    report["Percentage_Within_Cluster"] = (
        report["Customers"]
        / cluster_totals
        * 100
    )

    report["Churn_Rate"] = (
        report["Churned_Customers"]
        / report["Customers"]
        * 100
    )

    return report.round(2)


def generate_segment_insights(
    profiles,
    overall_churn_rate
):

    insights = []

    for _, row in profiles.iterrows():

        cluster = int(row["Cluster"])

        churn_rate = float(
            row["Churn_Rate"]
        )

        difference = (
            churn_rate - overall_churn_rate
        )

        if difference >= 5:

            category = "Above-average historical churn"

            recommendation = (
                "Investigate customer experience, "
                "engagement and product satisfaction."
            )

        elif difference <= -5:

            category = "Below-average historical churn"

            recommendation = (
                "Study service and engagement patterns "
                "that may support customer retention."
            )

        else:

            category = "Near-average historical churn"

            recommendation = (
                "Monitor customer satisfaction "
                "and engagement."
            )

        insights.append({
            "cluster": cluster,

            "customers": int(
                row["Total_Customers"]
            ),

            "churn_rate": churn_rate,

            "churn_difference_pp": round(
                difference,
                2
            ),

            "average_balance": float(
                row["Average_Balance"]
            ),

            "category": category,

            "recommendation": recommendation
        })

    return insights


def run_customer_segmentation(
    df,
    model_path=(
        "outputs/clustering/"
        "banking_workflow.joblib"
    ),
    output_dir="outputs/customer_segmentation",
    batch_size=1000
):

    print("\n===== CUSTOMER SEGMENTATION =====")

    clustered_data = assign_customer_clusters(
        df=df,
        model_path=model_path,
        batch_size=batch_size
    )

    profiles = calculate_cluster_profiles(
        clustered_data
    )

    geography = analyze_cluster_categories(
        clustered_data,
        "Geography"
    )

    membership = analyze_cluster_categories(
        clustered_data,
        "IsActiveMember"
    )

    products = analyze_cluster_categories(
        clustered_data,
        "NumOfProducts"
    )

    overall_churn_rate = float(
        clustered_data["Exited"].mean() * 100
    )

    insights = generate_segment_insights(
        profiles,
        overall_churn_rate
    )

    summary = {
        "total_customers": len(clustered_data),

        "number_of_clusters": int(
            clustered_data["Cluster"].nunique()
        ),

        "overall_churn_rate": round(
            overall_churn_rate,
            2
        ),

        "model_path": str(model_path),

        "model_retrained": False
    }

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    clustered_data[
        ["CustomerId", "Cluster", "Exited"]
    ].to_csv(
        output_dir / "customer_segments.csv",
        index=False
    )

    profiles.to_csv(
        output_dir / "cluster_profiles.csv",
        index=False
    )

    geography.to_csv(
        output_dir / "cluster_geography.csv",
        index=False
    )

    membership.to_csv(
        output_dir / "cluster_membership.csv",
        index=False
    )

    products.to_csv(
        output_dir / "cluster_products.csv",
        index=False
    )

    pd.DataFrame(insights).to_csv(
        output_dir / "segment_insights.csv",
        index=False
    )

    with (
        output_dir / "segmentation_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    with (
        output_dir / "segment_insights.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            insights,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n===== SEGMENTATION SUMMARY =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\n===== CLUSTER DISTRIBUTION =====")

    print(
        profiles[
            [
                "Cluster",
                "Total_Customers",
                "Customer_Percentage",
                "Churned_Customers",
                "Churn_Rate"
            ]
        ].to_string(index=False)
    )

    print("\n===== CUSTOMER PROFILES =====")

    print(
        profiles[
            [
                "Cluster",
                "Average_Age",
                "Average_Balance",
                "Average_Credit_Score",
                "Average_Products",
                "Active_Member_Rate"
            ]
        ].to_string(index=False)
    )

    print("\n===== SEGMENT INSIGHTS =====")

    for insight in insights:

        print(
            "\nCluster:",
            insight["cluster"]
        )

        print(
            "Category:",
            insight["category"]
        )

        print(
            "Churn Rate:",
            insight["churn_rate"]
        )

        print(
            "Recommendation:",
            insight["recommendation"]
        )

    print(
        "\nReports Saved:",
        output_dir
    )

    return {
        "status": "completed",

        "summary": summary,

        "clustered_data": clustered_data,

        "profiles": profiles,

        "geography": geography,

        "membership": membership,

        "products": products,

        "insights": insights,

        "output_directory": str(output_dir)
    }