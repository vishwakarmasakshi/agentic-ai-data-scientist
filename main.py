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
from core.clustering_engine import train_clustering_models


def select_data_source():

    print("\nSelect Data Source:")
    print("1. CSV")
    print("2. Excel")
    print("3. MySQL")

    choice = input(
        "\nEnter your choice: "
    ).strip().lower()

    if choice in ["1", "csv"]:

        return load_data(
            source_type="csv",
            file_path=input(
                "Enter CSV file path: "
            ).strip()
        )

    elif choice in ["2", "excel"]:

        return load_data(
            source_type="excel",
            file_path=input(
                "Enter Excel file path: "
            ).strip()
        )

    elif choice in ["3", "mysql"]:

        return load_data(
            source_type="mysql",
            host=input("Enter MySQL host: ").strip(),
            username=input("Enter username: ").strip(),
            password=getpass("Enter password: "),
            database=input("Enter database name: ").strip(),
            table_name=input("Enter table name: ").strip()
        )

    else:

        raise ValueError("Invalid data source")


def display_report(report):

    for key, value in report.items():

        print(f"\n{key}:")

        if isinstance(value, dict):

            for column, details in value.items():

                print(f"\nColumn: {column}")
                print(details)

        else:

            print(value)


def select_problem(df):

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

    display_report(problem_report)

    if problem_report["problem_type"] != "clustering":

        print("\nConfirm Problem Type:")

        print("1. Accept suggested problem")
        print("2. Binary classification")
        print("3. Multiclass classification")
        print("4. Regression")

        confirmation = input(
            "Enter your choice: "
        ).strip()

        options = {
            "1": problem_report["problem_type"],
            "2": "binary_classification",
            "3": "multiclass_classification",
            "4": "regression"
        }

        if confirmation not in options:

            raise ValueError("Invalid problem type")

        problem_report["problem_type"] = (
            options[confirmation]
        )

    print(
        "\nFinal Problem Type:",
        problem_report["problem_type"]
    )

    return problem_report


def select_excluded_columns(df):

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

    invalid_columns = [
        column
        for column in excluded_columns
        if column not in df.columns
    ]

    if invalid_columns:

        raise ValueError(
            f"Unknown columns: {invalid_columns}"
        )

    return excluded_columns


def select_feature_mode():

    print("\n===== FEATURE ENGINEERING =====")

    print("1. No additional features")
    print("2. Banking feature engineering")
    print("3. Banking feature engineering with log transformation")

    choice = input(
        "Select feature engineering mode: "
    ).strip()

    if choice == "1":

        return "none"

    elif choice == "2":

        return "banking"

    elif choice == "3":

        return "banking_log"

    else:

        raise ValueError("Invalid feature engineering mode")

    print("\n===== FEATURE ENGINEERING =====")

    print("1. No additional features")
    print("2. Banking feature engineering")

    choice = input(
        "Select feature engineering mode: "
    ).strip()

    if choice == "1":

        return "none"

    elif choice == "2":

        return "banking"

    else:

        raise ValueError("Invalid feature engineering mode")


def preview_preprocessing(
    X_train,
    X_val,
    feature_mode
):

    print("\n===== ADAPTIVE PREPROCESSING =====")

    pipeline = Pipeline([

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
        pipeline.fit_transform(X_train)
    )

    X_val_processed = (
        pipeline.transform(X_val)
    )

    feature_engineer = (
        pipeline.named_steps["features"]
    )

    preprocessor = (
        pipeline.named_steps["preprocessor"]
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

    print(
        "\nOriginal Training Shape:",
        X_train.shape
    )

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

    print("\nAdaptive preprocessing completed!")


def display_ml_report(report):

    print("\n===== MODEL LEADERBOARD =====")

    print(
        report["leaderboard"]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Candidate Model:")
    print(report["best_model_name"])

    print("\nTop Two Candidate Models:")
    print(report["top_two_models"])

    if report["failed_models"]:

        print("\nFailed Models:")
        print(report["failed_models"])


def run_supervised_learning(df, problem_report):

    print("\n===== DATA SPLITTING =====")

    problem_type = problem_report["problem_type"]

    excluded_columns = select_excluded_columns(df)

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

    print("\nExcluded Columns:")
    print(split_report["excluded_columns"])

    print(
        "\nDropped Missing Target Rows:",
        split_report["dropped_target_rows"]
    )

    print("\nTraining Features:", X_train.shape)
    print("Validation Features:", X_val.shape)
    print("Testing Features:", X_test.shape)

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        print("\nTraining Class Distribution:")
        print(y_train.value_counts())

        print("\nValidation Class Distribution:")
        print(y_val.value_counts())

    feature_mode = select_feature_mode()

    preview_preprocessing(
        X_train,
        X_val,
        feature_mode
    )

    print("\n===== MACHINE LEARNING ENGINE =====")

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        report = train_classification_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_mode=feature_mode
        )

        display_ml_report(report)

        print("\nBest Model Confusion Matrix:")

        print(
            report["confusion_matrices"][
                report["best_model_name"]
            ]
        )

    elif problem_type == "regression":

        report = train_regression_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            feature_mode=feature_mode
        )

        display_ml_report(report)

    else:

        raise ValueError("Unsupported problem type")

    print("\nSupervised learning completed!")

    return report


def run_clustering(df):

    print("\n===== CLUSTERING DATA PREPARATION =====")

    excluded_columns = select_excluded_columns(df)

    X = df.drop(
        columns=excluded_columns
    ).copy()

    if X.shape[1] == 0:

        raise ValueError("No input features available")

    print("\nSelected Input Features:")
    print(X.columns.tolist())

    print("\nOriginal Dataset Shape:", X.shape)

    if len(X) > 2000:

        print(
            "\nThe current clustering engine "
            "supports up to 2000 records."
        )

        print("1. Use a random sample of 2000 records")
        print("2. Cancel clustering")

        choice = input(
            "Enter your choice: "
        ).strip()

        if choice == "1":

            X = X.sample(
                n=2000,
                random_state=42
            )

            print("\nSampled Dataset Shape:", X.shape)

        elif choice == "2":

            print("\nClustering cancelled.")

            return None

        else:

            raise ValueError("Invalid choice")

    feature_mode = select_feature_mode()

    n_clusters = int(
        input("\nEnter number of clusters: ")
    )

    print("\n===== CLUSTERING ENGINE =====")

    report = train_clustering_models(
        X=X,
        feature_mode=feature_mode,
        n_clusters=n_clusters
    )

    display_ml_report(report)

    if report["best_model_name"] is not None:

        labels = report["cluster_labels"][
            report["best_model_name"]
        ]

        print("\nBest Model Cluster Distribution:")

        print(
            labels.value_counts().sort_index()
        )

        clustered_data = X.copy()

        clustered_data["Cluster"] = labels

        print("\nClustered Dataset Preview:")

        print(
            clustered_data.head().to_string(
                index=False
            )
        )

    else:

        print("\nNo valid clustering solution found.")

    print("\nClustering stage completed!")

    return report


def main():

    print("Agentic AI Data Scientist V2")

    df = select_data_source()

    print("\nDataset loaded successfully!")

    print("\nDataset Shape:", df.shape)

    print("\nDataset Preview:")

    print(df.head().to_string(index=False))

    print("\n===== DATA VALIDATION REPORT =====")

    validation_report = validate_data(df)

    display_report(validation_report)

    print("\nData validation completed!")

    print("\n===== AUTOMATED EDA REPORT =====")

    eda_report = perform_eda(df)

    display_report(eda_report)

    print("\nEDA completed!")

    problem_report = select_problem(df)

    if problem_report["problem_type"] == "clustering":

        run_clustering(df)

    else:

        run_supervised_learning(
            df,
            problem_report
        )


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nError:", error)