import os

from decimal import Decimal

import pandas as pd
import pymysql
import streamlit as st

MAX_ROWS = 50000

def load_docker_banking_data():

    required_variables = [
        "MYSQL_HOST",
        "MYSQL_PORT",
        "MYSQL_DATABASE",
        "MYSQL_USER",
        "MYSQL_PASSWORD"
    ]

    if not all(
        os.environ.get(name)
        for name in required_variables
    ):

        raise ValueError(
            "Docker MySQL configuration is incomplete."
        )

    if os.environ["MYSQL_USER"] != "agentic_reader":

        raise ValueError(
            "A read-only database account is required."
        )

    connection = pymysql.connect(
        host=os.environ["MYSQL_HOST"],

        port=int(os.environ["MYSQL_PORT"]),

        user=os.environ["MYSQL_USER"],

        password=os.environ["MYSQL_PASSWORD"],

        database=os.environ["MYSQL_DATABASE"],

        connect_timeout=5,

        read_timeout=30,

        write_timeout=10,

        charset="utf8mb4"
    )

    try:

        with connection.cursor() as cursor:

            cursor.execute(
                "START TRANSACTION READ ONLY"
            )

            cursor.execute(
                """
                SELECT *
                FROM bank_customers_analytics
                ORDER BY CustomerId
                LIMIT %s
                """,
                (MAX_ROWS + 1,)
            )

            columns = [
                column[0]
                for column in cursor.description
            ]

            rows = cursor.fetchall()

        if not rows:

            raise ValueError(
                "Banking database is empty."
            )

        if len(rows) > MAX_ROWS:

            raise ValueError(
                "Database exceeds the maximum row limit."
            )

        converted_rows = [
            [
                float(value)
                if isinstance(value, Decimal)
                else value
                for value in row
            ]
            for row in rows
        ]

        df = pd.DataFrame(
            converted_rows,
            columns=columns
        )

        return df

    finally:

        try:

            connection.rollback()

        finally:

            connection.close()

def show_docker_mysql_source(store_dataset):

    if not os.environ.get("MYSQL_HOST"):

        return

    with st.expander(
        "Docker MySQL — Banking Database"
    ):

        st.write(
            "Load banking customer records directly "
            "from the containerized MySQL database."
        )

        st.caption(
            "Connection uses a read-only database account."
        )

        if st.button(
            "Load Docker MySQL Dataset",
            key="load_docker_mysql_dataset"
        ):

            try:

                with st.spinner(
                    "Loading banking records..."
                ):

                    df = load_docker_banking_data()

                    store_dataset(
                        df,
                        "MySQL: bank_customers_analytics"
                    )

                st.success(
                    f"Loaded {len(df):,} customer records "
                    "from Docker MySQL."
                )

            except Exception as error:

                st.error(
                    "Unable to load Docker MySQL dataset. "
                    f"Error type: {type(error).__name__}"
                )