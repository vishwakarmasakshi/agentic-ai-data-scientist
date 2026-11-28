from getpass import getpass
from sklearn.pipeline import Pipeline

from core.data_loader import load_data
from core.data_validator import validate_data
from core.eda import perform_eda
from core.problem_analyzer import identify_problem
from core.data_splitter import split_dataset
from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer
from core.classification_engine import train_classification_models
from core.regression_engine import train_regression_models


def main():

    print("Agentic AI Data Scientist V2")

    # DATA INGESTION

    print("\nSelect Data Source:")
    print("1. CSV")
    print("2. Excel")
    print("3. MySQL")

    choice = input(
        "\nEnter your choice: "
    ).strip().lower()

    if choice in ["1", "csv"]:

        df = load_data(
            source_type="csv",
            file_path=input(
                "Enter CSV file path: "
            ).strip()
        )

    elif choice in ["2", "excel"]:

        df = load_data(
            source_type="excel",
            file_path=input(
                "Enter Excel file path: "
            ).strip()
        )

    elif choice in ["3", "mysql"]:

        df = load_data(
            source_type="mysql",
            host=input("Enter MySQL host: ").strip(),
            username=input("Enter username: ").strip(),
            password=getpass("Enter password: "),
            database=input("Enter database name: ").strip(),
            table_name=input("Enter table name: ").strip()
        )

    else:

        raise ValueError("Invalid data source")

    print("\nDataset loaded successfully!")

    print("\nDataset Shape:", df.shape)

    print("\nDataset Preview:")
    print(df.head().to_string(index=False))

    print("\nColumn Names:")
    print(df.columns.tolist())


    # DATA VALIDATION

    print("\n===== DATA VALIDATION REPORT =====")

    report = validate_data(df)

    for key, value in report.items():

        print(f"\n{key}:")
        print(value)

    print("\nData validation completed successfully!")


    # EXPLORATORY DATA ANALYSIS

    print("\n===== AUTOMATED EDA REPORT =====")

    eda_report = perform_eda(df)

    for key, value in eda_report.items():

        print(f"\n{key}:")

        if isinstance(value, dict):

            for column, frequency in value.items():

                print(f"\nColumn: {column}")
                print(frequency)

        else:

            print(value)

    print("\nEDA completed successfully!")


    # PROBLEM IDENTIFICATION

    print("\n===== PROBLEM IDENTIFICATION =====")

    print("1. Prediction")
    print("2. Clustering")

    objective = input(
        "\nEnter your objective: "
    ).strip().lower()

    if objective in ["1", "prediction"]:

        print("\nAvailable Columns:")
        print(df.columns.tolist())

        target = input(
            "Enter target column: "
        ).strip()

        problem_report = identify_problem(
            df,
            target=target
        )

    elif objective in ["2", "clustering"]:

        problem_report = identify_problem(
            df,
            objective="clustering"
        )

    else:

        raise ValueError("Invalid objective")

    print("\nProblem Analysis Report:")

    for key, value in problem_report.items():

        print(f"{key}: {value}")

    if problem_report["problem_type"] == "clustering":

        print("\nClustering engine will be added later.")

        return


    # CONFIRM PROBLEM TYPE

    print("\nConfirm Problem Type:")

    print("1. Accept suggested problem")
    print("2. Binary classification")
    print("3. Multiclass classification")
    print("4. Regression")

    confirmation = input(
        "Enter your choice: "
    ).strip()

    problem_options = {
        "1": problem_report["problem_type"],
        "2": "binary_classification",
        "3": "multiclass_classification",
        "4": "regression"
    }

    if confirmation not in problem_options:

        raise ValueError("Invalid problem type")

    problem_type = problem_options[confirmation]

    problem_report["problem_type"] = problem_type

    print("\nFinal Problem Type:", problem_type)

    print("\nProblem identification completed successfully!")


    # DATA SPLITTING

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
        problem_type=problem_type,
        excluded_columns=excluded_columns
    )

    X_train = split_report["X_train"]
    X_val = split_report["X_val"]
    X_test = split_report["X_test"]

    y_train = split_report["y_train"]
    y_val = split_report["y_val"]
    y_test = split_report["y_test"]

    print("\nExcluded Columns:", excluded_columns)

    print(
        "\nDropped Missing Target Rows:",
        split_report["dropped_target_rows"]
    )

    print("\nTraining Features:", X_train.shape)
    print("Training Target:", y_train.shape)

    print("\nValidation Features:", X_val.shape)
    print("Validation Target:", y_val.shape)

    print("\nTesting Features:", X_test.shape)
    print("Testing Target:", y_test.shape)

    print("\nSelected Input Features:")
    print(X_train.columns.tolist())

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        print("\nTraining Class Distribution:")
        print(y_train.value_counts())

        print("\nValidation Class Distribution:")
        print(y_val.value_counts())

    print("\nData splitting completed successfully!")


    # FEATURE ENGINEERING

    print("\n===== FEATURE ENGINEERING =====")

    print("1. No additional features")
    print("2. Banking feature engineering")

    feature_choice = input(
        "Select feature engineering mode: "
    ).strip()

    if feature_choice == "1":

        feature_mode = "none"

    elif feature_choice == "2":

        feature_mode = "banking"

    else:

        raise ValueError("Invalid feature engineering mode")


    # ADAPTIVE PREPROCESSING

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

    print("\nEngineered Features:")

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

    print("\nOriginal Training Shape:", X_train.shape)

    print(
        "Processed Training Shape:",
        X_train_processed.shape
    )

    print(
        "Processed Validation Shape:",
        X_val_processed.shape
    )

    print("\nTransformed Feature Names:")

    print(
        preprocessor.get_feature_names_out().tolist()
    )

    print("\nFeature engineering completed successfully!")

    print("\nAdaptive preprocessing completed successfully!")

    del X_train_processed
    del X_val_processed
    del preprocessing_pipeline


    # MACHINE LEARNING ENGINE

    print("\n===== MACHINE LEARNING ENGINE =====")

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        ml_report = train_classification_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_mode=feature_mode
        )

        print("\nClassification training completed!")

    elif problem_type == "regression":

        ml_report = train_regression_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_mode=feature_mode
        )

        print("\nRegression training completed!")

    else:

        raise ValueError("Unsupported machine learning problem")


    # COMMON MODEL LEADERBOARD

    print("\n===== MODEL LEADERBOARD =====")

    print(
        ml_report["leaderboard"]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Candidate Model:")
    print(ml_report["best_model_name"])

    print("\nTop Two Candidate Models:")
    print(ml_report["top_two_models"])

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        print("\nBest Model Confusion Matrix:")

        print(
            ml_report["confusion_matrices"][
                ml_report["best_model_name"]
            ]
        )

    if ml_report["failed_models"]:

        print("\nFailed Models:")
        print(ml_report["failed_models"])

    print("\nMachine learning training stage completed!")


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nError:", error)