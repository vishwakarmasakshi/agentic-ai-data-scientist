
from core.data_loader import load_data
from core.data_validator import validate_data
from core.eda import perform_eda
from core.problem_analyzer import identify_problem
from core.data_splitter import split_dataset
from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer

from sklearn.pipeline import Pipeline
from getpass import getpass


print("Agentic AI Data Scientist V2")

print("\nSelect Data Source:")
print("1. CSV")
print("2. Excel")
print("3. MySQL")

choice = input("\nEnter your choice: ").strip().lower()


try:

    # DATA INGESTION

    if choice in ["1", "csv"]:

        file_path = input("Enter CSV file path: ").strip()

        df = load_data(
            source_type="csv",
            file_path=file_path
        )

    elif choice in ["2", "excel"]:

        file_path = input("Enter Excel file path: ").strip()

        df = load_data(
            source_type="excel",
            file_path=file_path
        )

    elif choice in ["3", "mysql"]:

        host = input("Enter MySQL host: ").strip()

        username = input("Enter username: ").strip()

        password = getpass("Enter password: ")

        database = input("Enter database name: ").strip()

        table_name = input("Enter table name: ").strip()

        df = load_data(
            source_type="mysql",
            host=host,
            username=username,
            password=password,
            database=database,
            table_name=table_name
        )

    else:

        raise ValueError("Invalid choice")

    print("\nDataset loaded successfully!")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Preview:")
    print(df.head().to_string(index=False))

    print("\nColumn Names:")
    print(df.columns.tolist())


    # DATA VALIDATION

    report = validate_data(df)

    print("\n===== DATA VALIDATION REPORT =====")

    print("\nTotal Rows:", report["rows"])

    print("Total Columns:", report["columns"])

    print("\nTotal Missing Values:",
          report["total_missing"])

    print("\nMissing Values per Column:")
    print(report["missing_values"])

    print("\nMissing Value Percentage:")
    print(report["missing_percentage"])

    print("\nDuplicate Rows:",
          report["duplicate_rows"])

    print("\nNumerical Columns:")
    print(report["numerical_columns"])

    print("\nCategorical Columns:")
    print(report["categorical_columns"])

    print("\nData Types:")
    print(report["data_types"])

    print("\nUnique Values:")
    print(report["unique_values"])

    print("\nConstant Columns:")
    print(report["constant_columns"])

    print("\nCompletely Empty Columns:")
    print(report["empty_columns"])

    print("\nInfinite Values:",
          report["infinite_values"])

    print("\nDataset Memory:",
          report["memory_mb"], "MB")

    print("Available RAM:",
          report["available_ram_gb"], "GB")

    print("\nData validation completed successfully!")


    # EXPLORATORY DATA ANALYSIS

    eda_report = perform_eda(df)

    print("\n===== AUTOMATED EDA REPORT =====")

    print("\nDescriptive Statistics:")
    print(eda_report["statistics"])

    print("\nSkewness Analysis:")
    print(eda_report["skewness"])

    print("\nCorrelation Matrix:")

    if eda_report["correlation"] is None:

        print("Correlation skipped: too many numerical columns")

    else:

        print(eda_report["correlation"])

    print("\nOutlier Analysis:")
    print(eda_report["outliers"])

    print("\nCategorical Frequency Analysis:")

    for column, frequency in eda_report[
        "category_frequency"
    ].items():

        print(f"\nColumn: {column}")
        print(frequency)

    print("\nEDA completed successfully!")


    # PROBLEM IDENTIFICATION

    print("\n===== PROBLEM IDENTIFICATION =====")

    print("\nSelect Objective:")
    print("1. Prediction")
    print("2. Clustering")

    objective_choice = input(
        "\nEnter your objective: "
    ).strip().lower()

    if objective_choice in ["1", "prediction"]:

        print("\nAvailable Columns:")

        for column in df.columns:
            print(column)

        target = input(
            "\nEnter target column: "
        ).strip()

        problem_report = identify_problem(
            df,
            target=target
        )

    elif objective_choice in ["2", "clustering"]:

        problem_report = identify_problem(
            df,
            objective="clustering"
        )

    else:

        raise ValueError("Invalid objective")

    print("\nSuggested Problem Type:",
          problem_report["problem_type"])

    print("Reason:", problem_report["reason"])

    print("\nProblem Analysis Report:")

    for key, value in problem_report.items():

        print(f"{key}: {value}")


    # CONFIRM PROBLEM TYPE

    if problem_report["problem_type"] != "clustering":

        print("\nConfirm Problem Type:")
        print("1. Accept suggested problem")
        print("2. Binary classification")
        print("3. Multiclass classification")
        print("4. Regression")

        confirmation = input(
            "\nEnter your choice: "
        ).strip()

        problem_options = {
            "1": problem_report["problem_type"],
            "2": "binary_classification",
            "3": "multiclass_classification",
            "4": "regression"
        }

        if confirmation not in problem_options:

            raise ValueError("Invalid problem type")

        problem_report["problem_type"] = (
            problem_options[confirmation]
        )

    print("\nFinal Problem Type:",
          problem_report["problem_type"])

    print("\nProblem identification completed successfully!")


    # DATA SPLITTING

    if problem_report["problem_type"] != "clustering":

        print("\n===== DATA SPLITTING =====")

        print("\nAvailable Columns:")
        print(df.columns.tolist())

        excluded_input = input(
            "\nEnter columns to exclude (comma separated): "
        ).strip()

        excluded_columns = [
            column.strip()
            for column in excluded_input.split(",")
            if column.strip()
        ]

        split_report = split_dataset(
            df=df,
            target=problem_report["target_column"],
            problem_type=problem_report["problem_type"],
            excluded_columns=excluded_columns
        )

        print("\nExcluded Columns:")
        print(split_report["excluded_columns"])

        print("\nDropped Missing Target Rows:")
        print(split_report["dropped_target_rows"])

        print("\nTraining Features:",
              split_report["X_train"].shape)

        print("Training Target:",
              split_report["y_train"].shape)

        print("\nValidation Features:",
              split_report["X_val"].shape)

        print("Validation Target:",
              split_report["y_val"].shape)

        print("\nTesting Features:",
              split_report["X_test"].shape)

        print("Testing Target:",
              split_report["y_test"].shape)

        print("\nSelected Input Features:")
        print(split_report["X_train"].columns.tolist())

        if problem_report["problem_type"] in [
            "binary_classification",
            "multiclass_classification"
        ]:

            print("\nTraining Class Distribution:")
            print(split_report["y_train"].value_counts())

            print("\nValidation Class Distribution:")
            print(split_report["y_val"].value_counts())

            print("\nTesting Class Distribution:")
            print(split_report["y_test"].value_counts())

        print("\nData splitting completed successfully!")


        # FEATURE ENGINEERING

        print("\n===== FEATURE ENGINEERING =====")

        X_train = split_report["X_train"]
        X_val = split_report["X_val"]
        X_test = split_report["X_test"]

        y_train = split_report["y_train"]
        y_val = split_report["y_val"]
        y_test = split_report["y_test"]

        print("\nSelect Feature Engineering Mode:")
        print("1. No additional features")
        print("2. Banking feature engineering")

        feature_choice = input(
            "\nSelect feature engineering mode: "
        ).strip()

        if feature_choice == "1":

            feature_mode = "none"

        elif feature_choice == "2":

            feature_mode = "banking"

        else:

            raise ValueError("Invalid feature engineering mode")


        # FEATURE ENGINEERING AND PREPROCESSING PIPELINE

        print("\n===== ADAPTIVE PREPROCESSING =====")

        preprocessing_pipeline = Pipeline([

            (
                "features",
                FeatureEngineer(mode=feature_mode)
            ),

            (
                "preprocessor",
                build_preprocessor(
                    model_family="scaled"
                )
            )

        ])

        X_train_processed = (
            preprocessing_pipeline.fit_transform(X_train)
        )

        X_val_processed = (
            preprocessing_pipeline.transform(X_val)
        )

        feature_engineer = (
            preprocessing_pipeline.named_steps["features"]
        )

        preprocessor = (
            preprocessing_pipeline.named_steps["preprocessor"]
        )

        print("\nFeatures after Feature Engineering:")

        print(
            feature_engineer
            .get_feature_names_out()
            .tolist()
        )

        numerical_transformer = (
            preprocessor.named_transformers_["num"]
        )

        print("\nPreprocessing Decisions:")

        for column, decision in getattr(
            numerical_transformer,
            "decisions_",
            {}
        ).items():

            print(f"\nFeature: {column}")

            for key, value in decision.items():

                print(f"  {key}: {value}")

        print("\nOriginal Training Shape:")
        print(X_train.shape)

        print("\nFeature Engineering Output Shape:")
        print(feature_engineer.transform(X_train).shape)

        print("\nProcessed Training Shape:")
        print(X_train_processed.shape)

        print("\nProcessed Validation Shape:")
        print(X_val_processed.shape)

        print("\nFinal Transformed Feature Names:")

        print(
            preprocessor
            .get_feature_names_out()
            .tolist()
        )

        print("\nFeature engineering completed successfully!")

        print("\nAdaptive preprocessing completed successfully!")

        print("\nDataset ready for machine learning!")


    else:

        print(
            "\nClustering uses a separate data preparation workflow."
        )


except Exception as error:

    print("\nError:", error)