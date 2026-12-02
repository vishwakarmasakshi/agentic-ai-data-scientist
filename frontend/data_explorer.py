import re
import pandas as pd
import pymysql
import streamlit as st

from decimal import Decimal

from core.data_validator import validate_data
from core.problem_analyzer import identify_problem


MAX_ROWS = 50000
MAX_COLUMNS = 100
MAX_FILE_MB = 20
MAX_MEMORY_MB = 100


def check_dataset_limits(df):

    if df.empty:
        raise ValueError("Dataset is empty")

    if df.columns.has_duplicates:
        raise ValueError("Duplicate column names detected")

    if len(df) > MAX_ROWS:
        raise ValueError(
            f"Maximum supported rows: {MAX_ROWS:,}"
        )

    if len(df.columns) > MAX_COLUMNS:
        raise ValueError(
            f"Maximum supported columns: {MAX_COLUMNS}"
        )

    memory_mb = (
        df.memory_usage(deep=True).sum()
        / (1024 ** 2)
    )

    if memory_mb > MAX_MEMORY_MB:
        raise ValueError(
            "Dataset exceeds the configured memory limit"
        )


def reset_problem_configuration():

    st.session_state.pop(
        "problem_configuration", None
    )

    st.session_state.pop(
        "explorer_target", None
    )

    for key in list(st.session_state.keys()):

        if key.startswith("explorer_problem_"):

            st.session_state.pop(key, None)


def store_dataset(df, source_name):

    check_dataset_limits(df)

    report = validate_data(df)

    reset_problem_configuration()

    st.session_state["active_dataset"] = df

    st.session_state["dataset_source"] = source_name

    st.session_state["dataset_validation"] = report


def load_uploaded_dataset(file):

    if file.size > MAX_FILE_MB * 1024 ** 2:

        raise ValueError(
            f"Maximum upload size: {MAX_FILE_MB} MB"
        )

    file.seek(0)

    filename = file.name.lower()

    if filename.endswith(".csv"):

        df = pd.read_csv(
            file,
            nrows=MAX_ROWS + 1
        )

    elif filename.endswith(".xlsx"):

        df = pd.read_excel(
            file,
            engine="openpyxl",
            nrows=MAX_ROWS + 1
        )

    else:

        raise ValueError(
            "Unsupported file format"
        )

    check_dataset_limits(df)

    return df


def load_local_mysql(
    database,
    table_name,
    username,
    password,
    socket="/tmp/mysql.sock"
):

    for value in [database, table_name]:

        if not re.fullmatch(
            r"[A-Za-z0-9_]+",
            value
        ):

            raise ValueError(
                "Use letters, numbers and underscores "
                "in database and table names"
            )

    connection = pymysql.connect(
        user=username,
        password=password,
        database=database,
        unix_socket=socket,
        charset="utf8mb4",
        connect_timeout=10,
        read_timeout=30
    )

    try:

        with connection.cursor() as cursor:

            cursor.execute(
                "START TRANSACTION READ ONLY"
            )

            cursor.execute(
                f"SELECT * FROM `{table_name}` "
                f"LIMIT {MAX_ROWS + 1}"
            )

            columns = [
                item[0]
                for item in cursor.description
            ]

            records = cursor.fetchall()

            df = pd.DataFrame(
                records,
                columns=columns
            )

            for column in df.columns:

                if df[column].map(
                    lambda value: isinstance(
                        value, Decimal
                    )
                ).any():

                    df[column] = pd.to_numeric(
                        df[column],
                        errors="raise"
                    )

        check_dataset_limits(df)

        return df

    finally:

        connection.close()


def show_upload_interface():

    st.subheader("Select Data Source")

    source = st.radio(
        "Data source",
        ["CSV", "Excel", "MySQL"],
        horizontal=True
    )

    if source in ["CSV", "Excel"]:

        allowed_type = (
            ["csv"]
            if source == "CSV"
            else ["xlsx"]
        )

        uploaded_file = st.file_uploader(
            "Upload your dataset",
            type=allowed_type,
            key=f"upload_{source}"
        )

        st.caption(
            f"Maximum file size: {MAX_FILE_MB} MB"
        )

        if st.button(
            "Load and Validate Dataset",
            disabled=uploaded_file is None
        ):

            try:

                with st.spinner("Loading dataset..."):

                    df = load_uploaded_dataset(
                        uploaded_file
                    )

                    store_dataset(
                        df,
                        uploaded_file.name
                    )

                st.success(
                    "Dataset loaded successfully!"
                )

            except Exception as error:

                st.error(
                    f"Unable to load dataset: {error}"
                )

                st.info(
                    "Any previously loaded dataset "
                    "has been preserved."
                )

    else:

        st.info(
            "Connect to your local MySQL database "
            "using a read-only account."
        )

        with st.form(
            "mysql_connection",
            clear_on_submit=True
        ):

            database = st.text_input(
                "Database Name",
                value="agentic_ai_db"
            )

            table_name = st.text_input(
                "Table Name",
                value="bank_customers_analytics"
            )

            username = st.text_input(
                "Username",
                value="agentic_user"
            )

            password = st.text_input(
                "MySQL Password",
                type="password"
            )

            socket = st.text_input(
                "MySQL Socket",
                value="/tmp/mysql.sock"
            )

            submitted = st.form_submit_button(
                "Connect and Load Dataset"
            )

        if submitted:

            try:

                if username.strip().lower() == "root":

                    raise ValueError(
                        "Use a read-only database account"
                    )

                with st.spinner(
                    "Connecting to MySQL..."
                ):

                    df = load_local_mysql(
                        database=database.strip(),
                        table_name=table_name.strip(),
                        username=username.strip(),
                        password=password,
                        socket=socket.strip()
                    )

                    store_dataset(
                        df,
                        f"MySQL: {database}.{table_name}"
                    )

                st.success(
                    "MySQL dataset loaded successfully!"
                )

            except pymysql.MySQLError as error:

                st.error(
                    "MySQL connection or query failed. "
                    f"Error code: {error.args[0]}"
                )

            except Exception as error:

                st.error(str(error))


def show_dataset_overview(df, report):

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Rows",
        f"{report['rows']:,}"
    )

    col2.metric(
        "Columns",
        report["columns"]
    )

    col3.metric(
        "Missing Values",
        report["total_missing"]
    )

    col4.metric(
        "Duplicate Rows",
        report["duplicate_rows"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Numerical Columns",
        len(report["numerical_columns"])
    )

    col2.metric(
        "Categorical Columns",
        len(report["categorical_columns"])
    )

    col3.metric(
        "Dataset Memory",
        f"{report['memory_mb']} MB"
    )

    col4.metric(
        "Available RAM",
        f"{report['available_ram_gb']} GB"
    )

    st.subheader("Dataset Preview")

    preview_size = st.slider(
        "Number of records to display",
        min_value=5,
        max_value=100,
        value=10,
        step=5
    )

    st.dataframe(
        df.head(preview_size)
    )

    st.subheader("Column Information")

    column_report = pd.DataFrame({
        "Column": df.columns,

        "Data_Type":
            report["data_types"].values,

        "Missing_Values":
            report["missing_values"].values,

        "Missing_Percentage":
            report["missing_percentage"].values,

        "Unique_Values":
            report["unique_values"].values
    })

    st.dataframe(
        column_report,
        hide_index=True
    )

    st.download_button(
        "Download Column Report",
        data=column_report.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="column_information.csv",
        mime="text/csv"
    )


def show_data_quality(df, report):

    st.subheader("Data Quality Report")

    if report["total_missing"] > 0:

        st.warning(
            f"Missing values detected: "
            f"{report['total_missing']}"
        )

        missing = (
            report["missing_values"]
            .loc[
                report["missing_values"] > 0
            ]
        )

        st.bar_chart(missing)

    else:

        st.success("No missing values detected")

    if report["duplicate_rows"] > 0:

        st.warning(
            f"Duplicate rows detected: "
            f"{report['duplicate_rows']}"
        )

        with st.expander(
            "Preview duplicate records"
        ):

            st.dataframe(
                df.loc[
                    df.duplicated(keep=False)
                ].head(100)
            )

    else:

        st.success("No duplicate rows detected")

    if report["infinite_values"] > 0:

        st.warning(
            f"Infinite values detected: "
            f"{report['infinite_values']}"
        )

    else:

        st.success("No infinite values detected")

    if report["constant_columns"]:

        st.warning(
            "Constant columns: "
            + ", ".join(
                map(
                    str,
                    report["constant_columns"]
                )
            )
        )

    if report["empty_columns"]:

        st.warning(
            "Completely empty columns: "
            + ", ".join(
                map(
                    str,
                    report["empty_columns"]
                )
            )
        )

    st.caption(
        "Validation identifies data quality problems. "
        "The original dataset has not been modified."
    )


def show_eda(df, report):

    st.subheader("Exploratory Data Analysis")

    st.caption(
        "This is an exploratory preview of the full "
        "dataset, not the training-only model analysis."
    )

    numerical = report["numerical_columns"]

    categorical = report["categorical_columns"]

    if numerical:

        st.markdown("#### Numerical Statistics")

        numerical_data = df[numerical].replace(
            [
                float("inf"),
                float("-inf")
            ],
            float("nan")
        )

        st.dataframe(
            numerical_data.describe().T
        )

        selected = st.selectbox(
            "Select numerical feature",
            numerical
        )

        values = numerical_data[selected].dropna()

        if not values.empty:

            histogram = (
                pd.cut(
                    values,
                    bins=15,
                    duplicates="drop"
                )
                .value_counts(sort=False)
            )

            histogram.index = (
                histogram.index.astype(str)
            )

            st.bar_chart(histogram)

            st.caption(
                "Distribution of the selected feature"
            )

        else:

            st.warning(
                "No valid numerical values available."
            )

    if categorical:

        st.markdown("#### Categorical Analysis")

        selected = st.selectbox(
            "Select categorical feature",
            categorical
        )

        frequency = (
            df[selected]
            .astype("string")
            .fillna("(Missing)")
            .value_counts()
            .head(20)
        )

        st.bar_chart(frequency)

        st.dataframe(
            frequency.rename("Count")
            .reset_index(),
            hide_index=True
        )

        st.caption(
            "Showing up to 20 categories."
        )

    if len(numerical) >= 2:

        st.markdown("#### Correlation Matrix")

        correlation = (
            df[numerical]
            .replace(
                [
                    float("inf"),
                    float("-inf")
                ],
                float("nan")
            )
            .corr()
        )

        st.dataframe(
            correlation.round(3)
        )

        st.caption(
            "Correlation describes association, "
            "not causation."
        )


def show_problem_configuration(df):

    st.subheader("Problem Identification")

    objective = st.radio(
        "What do you want to do?",
        ["Prediction", "Clustering"],
        horizontal=True
    )

    try:

        if objective == "Clustering":

            target = None

            problem_report = identify_problem(
                df,
                objective="clustering"
            )

            problem_type = "clustering"

        else:

            target = st.selectbox(
                "Select Target Column",
                options=list(df.columns),
                index=None,
                placeholder="Choose what to predict",
                key="explorer_target"
            )

            if target is None:

                st.session_state.pop(
                    "problem_configuration",
                    None
                )

                st.info(
                    "Select the column you want "
                    "the model to predict."
                )

                return

            problem_report = identify_problem(
                df,
                target=target
            )

            suggested = problem_report[
                "problem_type"
            ]

            st.success(
                "Suggested problem: "
                + suggested.replace("_", " ").title()
            )

            supported_problems = [
                "binary_classification",
                "multiclass_classification",
                "regression"
            ]

            problem_type = st.selectbox(
                "Confirm Problem Type",
                options=supported_problems,
                index=(
                    supported_problems.index(suggested)
                    if suggested in supported_problems
                    else 0
                ),
                format_func=lambda value:
                    value.replace("_", " ").title(),
                key=f"explorer_problem_{target}"
            )

        current_configuration = {
            "target_column": target,
            "problem_type": problem_type
        }

        previous_configuration = (
            st.session_state.get(
                "problem_configuration"
            )
        )

        if (
            previous_configuration is not None
            and previous_configuration != current_configuration
        ):

            st.session_state.pop(
                "problem_configuration",
                None
            )

        st.markdown("#### Problem Analysis Report")

        st.dataframe(
            pd.DataFrame([
                {
                    "Parameter": key,
                    "Value": str(value)
                }
                for key, value in problem_report.items()
            ]),
            hide_index=True
        )

        if st.button("Confirm Problem Configuration"):

            if problem_type != "clustering":

                unique_count = df[target].nunique()

                if unique_count < 2:

                    raise ValueError(
                        "Target must contain at least "
                        "two distinct valid values"
                    )

                if (
                    problem_type == "binary_classification"
                    and unique_count != 2
                ):

                    raise ValueError(
                        "Binary classification requires "
                        "exactly two target classes"
                    )

                if (
                    problem_type == "multiclass_classification"
                    and unique_count < 3
                ):

                    raise ValueError(
                        "Multiclass classification requires "
                        "at least three target classes"
                    )

                if (
                    problem_type == "regression"
                    and not pd.api.types.is_numeric_dtype(
                        df[target]
                    )
                ):

                    raise ValueError(
                        "Regression requires a numerical target"
                    )

            st.session_state[
                "problem_configuration"
            ] = current_configuration

            st.success(
                "Problem configuration saved successfully!"
            )

        configuration = st.session_state.get(
            "problem_configuration"
        )

        if configuration is not None:

            st.write(
                "Confirmed configuration:",
                configuration
            )

        st.info(
            "The Agentic ML training interface "
            "will be connected in the next step."
        )

    except Exception as error:

        st.session_state.pop(
            "problem_configuration",
            None
        )

        st.error(
            f"Problem identification failed: {error}"
        )


def show_data_explorer():

    st.title("Data Explorer")

    from frontend.docker_mysql import show_docker_mysql_source

    show_docker_mysql_source(store_dataset)


    st.write(
        "Upload, validate and explore your dataset."
    )

    show_upload_interface()

    if "active_dataset" not in st.session_state:

        st.info(
            "Upload a CSV or Excel file, "
            "or connect to MySQL to begin."
        )

        return

    st.divider()

    df = st.session_state["active_dataset"]

    report = st.session_state["dataset_validation"]

    st.success(
        "Active Dataset: "
        + st.session_state["dataset_source"]
    )

    if st.button("Clear Active Dataset"):

        for key in [
            "active_dataset",
            "dataset_source",
            "dataset_validation"
        ]:

            st.session_state.pop(key, None)

        reset_problem_configuration()

        st.rerun()

    section = st.radio(
        "Explore Dataset",
        [
            "Overview",
            "Data Quality",
            "EDA",
            "Problem Identification"
        ],
        horizontal=True
    )

    if section == "Overview":

        show_dataset_overview(df, report)

    elif section == "Data Quality":

        show_data_quality(df, report)

    elif section == "EDA":

        show_eda(df, report)

    elif section == "Problem Identification":

        show_problem_configuration(df)