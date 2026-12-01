import json
import pandas as pd
import numpy as np

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from getpass import getpass

from analytics.banking_analytics import (
    REQUIRED_COLUMNS,
    validate_banking_data,
    run_banking_analytics
)

from analytics.business_insights import (
    run_business_insights
)

from analytics.risk_analysis import (
    run_risk_analysis
)

from analytics.customer_segmentation import (
    run_customer_segmentation
)

from analytics.sql_analytics import (
    create_connection,
    run_sql_analytics
)

from analytics.visualizations import (
    run_banking_visualizations
)


def verify_database_consistency(df, connection):

    columns = list(REQUIRED_COLUMNS)

    query = (
        "SELECT "
        + ", ".join(f"`{column}`" for column in columns)
        + " FROM bank_customers_analytics"
    )

    with connection.cursor() as cursor:

        cursor.execute(query)

        records = cursor.fetchall()

    sql_data = pd.DataFrame(
        records,
        columns=columns
    )

    sql_data = validate_banking_data(sql_data)

    csv_data = df[columns].copy()

    sql_data = sql_data[columns].copy()

    for column in columns:

        if column in ["Geography", "Gender"]:

            csv_data[column] = (
                csv_data[column].astype(str)
            )

            sql_data[column] = (
                sql_data[column].astype(str)
            )

        elif column in ["Balance", "EstimatedSalary"]:

            csv_data[column] = (
                pd.to_numeric(csv_data[column])
                .astype(float)
            )

            sql_data[column] = (
                pd.to_numeric(sql_data[column])
                .astype(float)
            )

        else:

            csv_data[column] = pd.to_numeric(
                csv_data[column]
            )

            sql_data[column] = pd.to_numeric(
                sql_data[column]
            )

    csv_data = csv_data.sort_values(
        "CustomerId"
    ).reset_index(drop=True)

    sql_data = sql_data.sort_values(
        "CustomerId"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        csv_data,
        sql_data,
        check_dtype=False,
        check_exact=True
    )

    print("CSV and MySQL customer records match!")

    return {
        "status": "completed",
        "verified_records": len(csv_data)
    }


def verify_banking_results(
    data,
    banking,
    risk,
    segmentation,
    sql,
    visualizations
):

    kpis = banking["kpis"]

    total = len(data)

    churned = int(data["Exited"].sum())

    retained = total - churned

    if kpis["total_customers"] != total:

        raise ValueError("Banking customer count mismatch")

    if kpis["churned_customers"] != churned:

        raise ValueError("Banking churn count mismatch")

    if kpis["retained_customers"] != retained:

        raise ValueError("Banking retention count mismatch")

    risk_summary = risk["summary"]

    if risk_summary["total_scored_customers"] != retained:

        raise ValueError("Risk scoring count mismatch")

    risk_total = (
        risk_summary["high_risk_customers"]
        + risk_summary["medium_risk_customers"]
        + risk_summary["low_risk_customers"]
    )

    if risk_total != retained:

        raise ValueError("Risk distribution mismatch")

    profiles = segmentation["profiles"]

    if profiles["Total_Customers"].sum() != total:

        raise ValueError("Segmentation count mismatch")

    if profiles["Churned_Customers"].sum() != churned:

        raise ValueError("Cluster churn count mismatch")

    sql_kpis = sql["reports"][
        "banking_kpis"
    ].iloc[0]

    comparisons = {
        "Total_Customers": "total_customers",

        "Churned_Customers": "churned_customers",

        "Retained_Customers": "retained_customers",

        "Churn_Rate": "churn_rate",

        "Retention_Rate": "retention_rate",

        "Active_Customers": "active_customers",

        "Total_Balance": "total_account_balance",

        "Churned_Balance": "churned_customer_balance"
    }

    for sql_key, python_key in comparisons.items():

        if not np.isclose(
            float(sql_kpis[sql_key]),
            float(kpis[python_key]),
            rtol=0,
            atol=0.01
        ):

            raise ValueError(
                f"Python and SQL mismatch: {sql_key}"
            )

        print("PASSED: SQL comparison", sql_key)

    charts = visualizations["charts"]

    if len(charts) != 15:

        raise ValueError("Expected 15 charts")

    for name, path in charts.items():

        chart_path = Path(path)

        if not chart_path.is_file():

            raise FileNotFoundError(str(chart_path))

        with chart_path.open("rb") as file:

            if file.read(8) != b"\x89PNG\r\n\x1a\n":

                raise ValueError(
                    f"Invalid PNG chart: {name}"
                )

        print("PASSED: Chart", name)

    print("All integrated verification checks passed!")

    return {
        "status": "completed",

        "verified_customers": total,

        "verified_sql_kpis": len(comparisons),

        "verified_charts": len(charts)
    }


def run_banking_workflow(
    df,
    connection,
    churn_model_path=(
        "outputs/supervised/"
        "run_e336c11f86dc/model.joblib"
    ),
    clustering_model_path=(
        "outputs/clustering/"
        "banking_workflow.joblib"
    ),
    output_root="outputs/banking_runs",
    medium_threshold=0.25,
    high_threshold=0.50,
    minimum_segment_size=30,
    minimum_difference=5.0
):

    print("\n===== BANKING INTELLIGENCE WORKFLOW =====")

    data = validate_banking_data(df)

    for model_path in [
        churn_model_path,
        clustering_model_path
    ]:

        if not Path(model_path).is_file():

            raise FileNotFoundError(
                f"Saved model missing: {model_path}"
            )

    run_id = "run_" + uuid4().hex[:12]

    run_dir = Path(output_root) / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest_path = run_dir / "workflow_summary.json"

    summary = {
        "run_id": run_id,

        "status": "running",

        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_customers": len(data),

        "model_retrained": False,

        "risk_historical_demo": True,

        "churn_model_path": str(churn_model_path),

        "clustering_model_path": str(
            clustering_model_path
        ),

        "stages": {},

        "configuration": {
            "medium_threshold": medium_threshold,
            "high_threshold": high_threshold,
            "minimum_segment_size": minimum_segment_size,
            "minimum_difference": minimum_difference
        }
    }

    def save_summary():

        manifest_path.write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False
            ),
            encoding="utf-8"
        )

    def execute_stage(name, function):

        print(f"\n===== STAGE: {name.upper()} =====")

        summary["stages"][name] = "running"

        save_summary()

        try:

            result = function()

            if result.get("status") != "completed":

                raise RuntimeError(
                    f"Stage did not complete: {name}"
                )

            summary["stages"][name] = "completed"

            save_summary()

            return result

        except Exception:

            summary["stages"][name] = "failed"

            save_summary()

            raise

    save_summary()

    try:

        with connection.cursor() as cursor:

            cursor.execute(
                "SET TRANSACTION ISOLATION LEVEL "
                "REPEATABLE READ"
            )

            cursor.execute(
                "START TRANSACTION "
                "WITH CONSISTENT SNAPSHOT, READ ONLY"
            )

        consistency = execute_stage(
            "database_consistency",
            lambda: verify_database_consistency(
                data,
                connection
            )
        )

        banking = execute_stage(
            "banking_analytics",
            lambda: run_banking_analytics(
                df=data,

                output_dir=(
                    run_dir / "banking_analytics"
                ),

                minimum_segment_size=minimum_segment_size
            )
        )

        insights = execute_stage(
            "business_insights",
            lambda: run_business_insights(
                analytics_dir=(
                    run_dir / "banking_analytics"
                ),

                output_dir=(
                    run_dir / "business_insights"
                ),

                minimum_segment_size=minimum_segment_size,

                minimum_difference=minimum_difference
            )
        )

        risk = execute_stage(
            "risk_analysis",
            lambda: run_risk_analysis(
                df=data,

                model_path=churn_model_path,

                output_dir=run_dir / "risk_analysis",

                medium_threshold=medium_threshold,

                high_threshold=high_threshold,

                historical_demo=True
            )
        )

        segmentation = execute_stage(
            "customer_segmentation",
            lambda: run_customer_segmentation(
                df=data,

                model_path=clustering_model_path,

                output_dir=(
                    run_dir / "customer_segmentation"
                )
            )
        )

        sql = execute_stage(
            "sql_analytics",
            lambda: run_sql_analytics(
                connection=connection,

                output_dir=run_dir / "sql_analytics"
            )
        )

        visualizations = execute_stage(
            "banking_visualizations",
            lambda: run_banking_visualizations(
                outputs_root=run_dir
            )
        )

        verification = execute_stage(
            "verification",
            lambda: verify_banking_results(
                data,
                banking,
                risk,
                segmentation,
                sql,
                visualizations
            )
        )

        summary.update({
            "status": "completed",

            "completed_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "database_verified_records":
                consistency["verified_records"],

            "churn_rate":
                banking["kpis"]["churn_rate"],

            "churned_customers":
                banking["kpis"]["churned_customers"],

            "retained_customers":
                banking["kpis"]["retained_customers"],

            "total_business_insights":
                len(insights["insights"]),

            "high_risk_customers":
                risk["summary"]["high_risk_customers"],

            "medium_risk_customers":
                risk["summary"]["medium_risk_customers"],

            "low_risk_customers":
                risk["summary"]["low_risk_customers"],

            "number_of_clusters":
                segmentation["summary"]["number_of_clusters"],

            "total_sql_queries":
                len(sql["reports"]),

            "total_charts":
                len(visualizations["charts"]),

            "verification": verification
        })

        save_summary()

    except Exception as error:

        summary["status"] = "failed"

        summary["error_type"] = type(error).__name__

        summary["completed_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        save_summary()

        print("\nBanking workflow failed:", error)

        print(
            "Existing models and original reports "
            "have been preserved."
        )

        print("Partial Run Directory:", run_dir)

        raise

    finally:

        connection.rollback()

    print("\n===== FINAL BANKING WORKFLOW SUMMARY =====")

    for key, value in summary.items():

        if key not in ["stages", "configuration"]:

            print(f"{key}: {value}")

    print("\nWorkflow Directory:", run_dir)

    print("Workflow Summary:", manifest_path)

    print("\nBanking Intelligence Workflow completed!")

    return {
        "status": "completed",

        "summary": summary,

        "banking": banking,

        "business_insights": insights,

        "risk_analysis": risk,

        "segmentation": segmentation,

        "sql_analytics": sql,

        "visualizations": visualizations,

        "output_directory": str(run_dir)
    }


def main():

    df = pd.read_csv(
        "data/Churn_Modelling.csv"
    )

    password = getpass(
        "MySQL password for agentic_user: "
    )

    connection = create_connection(
        username="agentic_user",
        password=password,
        socket="/tmp/mysql.sock"
    )

    try:

        run_banking_workflow(
            df=df,
            connection=connection
        )

    finally:

        connection.close()


if __name__ == "__main__":

    main()