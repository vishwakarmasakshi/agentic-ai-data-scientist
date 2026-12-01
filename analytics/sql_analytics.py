import argparse
import json
import pandas as pd
import pymysql

from decimal import Decimal
from getpass import getpass
from pathlib import Path

from analytics.banking_analytics import (
    validate_banking_data
)


def create_connection(username, password, socket=None):

    settings = {
        "host": "127.0.0.1",
        "user": username,
        "password": password,
        "database": "agentic_ai_db",
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.DictCursor
    }

    if socket:
        settings["unix_socket"] = socket

    return pymysql.connect(**settings)


def import_banking_data(connection, df):

    data = validate_banking_data(df)

    create_query = """
    CREATE TABLE IF NOT EXISTS bank_customers_analytics (
        CustomerId BIGINT PRIMARY KEY,
        CreditScore INT NOT NULL,
        Geography VARCHAR(100) NOT NULL,
        Gender VARCHAR(50) NOT NULL,
        Age INT NOT NULL,
        Tenure INT NOT NULL,
        Balance DECIMAL(18,2) NOT NULL,
        NumOfProducts INT NOT NULL,
        HasCrCard TINYINT NOT NULL,
        IsActiveMember TINYINT NOT NULL,
        EstimatedSalary DECIMAL(18,2) NOT NULL,
        Exited TINYINT NOT NULL,

        CHECK (Exited IN (0, 1)),
        CHECK (HasCrCard IN (0, 1)),
        CHECK (IsActiveMember IN (0, 1))
    )
    """

    insert_query = """
    INSERT INTO bank_customers_analytics (
        CustomerId,
        CreditScore,
        Geography,
        Gender,
        Age,
        Tenure,
        Balance,
        NumOfProducts,
        HasCrCard,
        IsActiveMember,
        EstimatedSalary,
        Exited
    )
    VALUES (
        %s, %s, %s, %s, %s, %s,
        %s, %s, %s, %s, %s, %s
    )
    """

    columns = [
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

    integer_columns = [
        "CustomerId",
        "CreditScore",
        "Age",
        "Tenure",
        "NumOfProducts"
    ]

    for column in integer_columns:

        values = pd.to_numeric(data[column])

        if (values % 1 != 0).any():

            raise ValueError(
                f"Non-integer values in {column}"
            )

    try:

        with connection.cursor() as cursor:

            cursor.execute(create_query)

            cursor.execute("""
                SELECT COUNT(*) AS total
                FROM bank_customers_analytics
            """)

            existing_records = cursor.fetchone()["total"]

            if existing_records > 0:

                raise ValueError(
                    "Analytics table already contains records. "
                    "Import stopped to prevent duplication."
                )

            rows = []

            for row in data[columns].itertuples(
                index=False,
                name=None
            ):

                rows.append((
                    int(row[0]),
                    int(row[1]),
                    str(row[2]),
                    str(row[3]),
                    int(row[4]),
                    int(row[5]),
                    Decimal(str(row[6])),
                    int(row[7]),
                    int(row[8]),
                    int(row[9]),
                    Decimal(str(row[10])),
                    int(row[11])
                ))

                if len(rows) == 1000:

                    cursor.executemany(
                        insert_query,
                        rows
                    )

                    rows.clear()

            if rows:

                cursor.executemany(
                    insert_query,
                    rows
                )

            cursor.execute("""
                SELECT
                    COUNT(*) AS total_customers,
                    SUM(Exited) AS churned_customers
                FROM bank_customers_analytics
            """)

            result = cursor.fetchone()

            assert result["total_customers"] == len(data)

            assert int(result["churned_customers"]) == int(
                data["Exited"].sum()
            )

        connection.commit()

        print("\n===== MYSQL DATA IMPORT =====")

        print(
            "Total Records:",
            result["total_customers"]
        )

        print(
            "Churned Customers:",
            result["churned_customers"]
        )

        print("Data imported successfully!")

        return result

    except Exception:

        connection.rollback()

        raise


SQL_QUERIES = {

    "banking_kpis": """
        SELECT
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            COUNT(*) - SUM(Exited) AS Retained_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate,
            ROUND((1 - AVG(Exited)) * 100, 2)
                AS Retention_Rate,
            SUM(IsActiveMember) AS Active_Customers,
            SUM(Balance) AS Total_Balance,
            SUM(CASE
                WHEN Exited = 1 THEN Balance
                ELSE 0
            END) AS Churned_Balance
        FROM bank_customers_analytics
    """,

    "geography_analysis": """
        SELECT
            Geography,
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate,
            ROUND(AVG(Balance), 2) AS Average_Balance
        FROM bank_customers_analytics
        GROUP BY Geography
        ORDER BY Churn_Rate DESC
    """,

    "product_analysis": """
        SELECT
            NumOfProducts,
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate
        FROM bank_customers_analytics
        GROUP BY NumOfProducts
        ORDER BY Churn_Rate DESC
    """,

    "membership_analysis": """
        SELECT
            CASE
                WHEN IsActiveMember = 1 THEN 'Active'
                ELSE 'Inactive'
            END AS Membership_Status,
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate
        FROM bank_customers_analytics
        GROUP BY IsActiveMember
        ORDER BY Churn_Rate DESC
    """,

    "age_group_analysis": """
        WITH customer_groups AS (
            SELECT
                CASE
                    WHEN Age < 30 THEN 'Under 30'
                    WHEN Age < 40 THEN '30-39'
                    WHEN Age < 50 THEN '40-49'
                    WHEN Age < 60 THEN '50-59'
                    ELSE '60 and above'
                END AS Age_Group,
                Exited
            FROM bank_customers_analytics
        )
        SELECT
            Age_Group,
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate
        FROM customer_groups
        GROUP BY Age_Group
        ORDER BY Churn_Rate DESC
    """,

    "regional_churn_ranking": """
        WITH regional_summary AS (
            SELECT
                Geography,
                COUNT(*) AS Total_Customers,
                SUM(Exited) AS Churned_Customers,
                AVG(Exited) * 100 AS Churn_Rate
            FROM bank_customers_analytics
            GROUP BY Geography
        )
        SELECT
            DENSE_RANK() OVER (
                ORDER BY Churn_Rate DESC
            ) AS Churn_Rank,
            Geography,
            Total_Customers,
            Churned_Customers,
            ROUND(Churn_Rate, 2) AS Churn_Rate
        FROM regional_summary
        ORDER BY Churn_Rank
    """,

    "above_average_churn": """
        SELECT
            Geography,
            NumOfProducts,
            COUNT(*) AS Total_Customers,
            SUM(Exited) AS Churned_Customers,
            ROUND(AVG(Exited) * 100, 2) AS Churn_Rate
        FROM bank_customers_analytics
        GROUP BY Geography, NumOfProducts
        HAVING COUNT(*) >= 30
        AND AVG(Exited) > (
            SELECT AVG(Exited)
            FROM bank_customers_analytics
        )
        ORDER BY Churn_Rate DESC
    """
}


def run_sql_analytics(
    connection,
    output_dir="outputs/sql_analytics"
):

    print("\n===== SQL BANKING ANALYTICS =====")

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {}

    with connection.cursor() as cursor:

        for name, query in SQL_QUERIES.items():

            cursor.execute(query)

            records = cursor.fetchall()

            columns = [
                item[0]
                for item in cursor.description
            ]

            report = pd.DataFrame(
                records,
                columns=columns
            )

            report.to_csv(
                output_dir / f"{name}.csv",
                index=False
            )

            reports[name] = report

            print(f"\n===== {name.upper()} =====")

            print(
                report.to_string(index=False)
            )

    if int(
        reports["banking_kpis"].iloc[0]["Total_Customers"]
    ) == 0:

        raise ValueError("Analytics table is empty")

    metadata = {
        "status": "completed",
        "database": "agentic_ai_db",
        "table": "bank_customers_analytics",
        "total_queries": len(reports),
        "reports": list(reports.keys())
    }

    with (output_dir / "sql_summary.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nSQL Analytics completed!")

    print("Reports Saved:", output_dir)

    return {
        "status": "completed",
        "reports": reports,
        "output_directory": str(output_dir)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["import", "report"]
    )

    parser.add_argument(
        "--socket",
        default=None
    )

    args = parser.parse_args()

    username = (
        "root"
        if args.mode == "import"
        else "agentic_user"
    )

    password = getpass(
        f"MySQL password for {username}: "
    )

    connection = create_connection(
        username,
        password,
        args.socket
    )

    try:

        if args.mode == "import":

            df = pd.read_csv(
                "data/Churn_Modelling.csv"
            )

            import_banking_data(
                connection,
                df
            )

        else:

            run_sql_analytics(connection)

    finally:

        connection.close()


if __name__ == "__main__":

    main()