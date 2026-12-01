from getpass import getpass
from pathlib import Path
from uuid import uuid4

import argparse
import json
import pandas as pd

from core.supervised_workflow import (
    run_supervised_workflow,
    evaluate_bundle
)

from core.supervised_prediction import (
    save_supervised_model,
    load_supervised_model,
    predict_supervised
)

from core.clustering_workflow import run_clustering_workflow
from core.data_loader import load_data
from core.data_validator import validate_data
from core.eda import perform_eda
from core.problem_analyzer import identify_problem
from core.data_splitter import split_dataset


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

        raise ValueError(
            "Invalid feature engineering mode"
        )


def run_supervised_learning(df, problem_report):

    problem_type = problem_report["problem_type"]

    target = problem_report["target_column"]

    excluded = select_excluded_columns(df)

    valid = df.dropna(subset=[target])

    duplicates = int(valid.duplicated().sum())

    if duplicates:

        print(
            f"{duplicates} repeated complete records "
            "after filtering missing targets."
        )

        print(
            valid[valid.duplicated(keep=False)]
            .head(10)
            .to_string(index=False)
        )

        confirmation = input(
            "Remove exact duplicate rows? [y/N]: "
        ).strip().lower()

        if confirmation != "y":

            raise ValueError(
                "Review duplicates before continuing; "
                "original data unchanged"
            )

        df = df.drop_duplicates().copy()

    data = split_dataset(
        df,
        target,
        problem_type,
        excluded_columns=excluded
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    print(
        "Training / validation / test shapes:",
        X_train.shape,
        X_val.shape,
        data["X_test"].shape
    )

    print("\n===== TRAINING-ONLY EDA =====")

    display_report(
        perform_eda(X_train)
    )

    feature_mode = select_feature_mode()

    positive_label = None
    objective = None

    if problem_type == "binary_classification":

        labels = sorted(
            y_train.unique().tolist()
        )

        for i, label in enumerate(labels, 1):

            print(f"{i}. {label}")

        default = "2" if labels == [0, 1] else ""

        choice = input(
            "Select positive class number"
            + (" [2]: " if default else ": ")
        ).strip() or default

        if choice not in ("1", "2"):

            raise ValueError(
                "Select a valid positive class"
            )

        positive_label = labels[int(choice) - 1]

        objective = input(
            "Objective F1 (balanced) or "
            "F2 (recall-focused) [F1]: "
        ).strip().upper() or "F1"

    elif problem_type == "regression":

        objective = input(
            "Objective RMSE or MAE [RMSE]: "
        ).strip().upper() or "RMSE"

    budget = int(
        input(
            "Configurations per algorithm "
            "[4; 1 for quick, 8 for full grid]: "
        ).strip() or "4"
    )

    if not 1 <= budget <= 8:

        raise ValueError(
            "Choose a budget from 1 to 8"
        )

    report = run_supervised_workflow(
        X_train,
        y_train,
        X_val,
        y_val,
        problem_type=problem_type,
        feature_mode=feature_mode,
        positive_label=positive_label,
        objective=objective,
        max_configs_per_model=budget
    )

    print("\n===== AUTOMATIC MODEL LEADERBOARD =====")

    print(
        report["leaderboard"]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nSelected configuration:",
        report["bundle"]["configuration"]
    )

    print("\nValidation results:")

    display_report({
        key: value
        for key, value in report["validation_results"].items()
        if key != "Classification_Report"
    })

    if report["beats_dummy"] is not True:

        print(
            "Warning: selected candidate has not demonstrated "
            "improvement over the dummy baseline."
        )

    if report["failed_trials"]:

        print(
            "Failed configurations:",
            report["failed_trials"]
        )

    output = (
        Path("outputs/supervised")
        / ("run_" + uuid4().hex[:12])
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    bundle = report["bundle"]

    bundle["target_column"] = target

    bundle["excluded_columns"] = excluded

    bundle["duplicate_rows_removed"] = duplicates

    path = save_supervised_model(
        bundle,
        output / "model.joblib"
    )

    report["leaderboard"].to_csv(
        output / "leaderboard.csv",
        index=False
    )

    with (output / "validation.json").open("w") as file:

        json.dump(
            report["validation_results"],
            file,
            indent=2,
            allow_nan=False
        )

    print("Saved model:", path)

    if report["beats_dummy"] is not True:

        print(
            "Final test skipped because improvement "
            "over the baseline was not established."
        )

    elif input(
        "Freeze configuration and evaluate "
        "the held-out test once? [y/N]: "
    ).strip().lower() == "y":

        test_report = evaluate_bundle(
            bundle,
            data["X_test"],
            data["y_test"]
        )

        with (output / "final_test.json").open("x") as file:

            json.dump(
                test_report,
                file,
                indent=2,
                allow_nan=False
            )

        print("\n===== FINAL TEST RESULTS =====")

        display_report({
            key: value
            for key, value in test_report.items()
            if key != "Classification_Report"
        })

        report["test_results"] = test_report

    else:

        print("Final test was not evaluated.")

    return report


def run_agentic_learning(df, problem_report):

    from agents.agentic_workflow import run_agentic_workflow

    print("\n===== AGENTIC SUPERVISED LEARNING =====")

    problem_type = problem_report["problem_type"]

    target = problem_report["target_column"]

    excluded = select_excluded_columns(df)

    if target in excluded:

        raise ValueError(
            "Cannot exclude target column"
        )

    duplicates = int(df.duplicated().sum())

    remove_duplicates = False

    if duplicates:

        print("Duplicate Records:", duplicates)

        print(
            df[df.duplicated(keep=False)]
            .head(10)
            .to_string(index=False)
        )

        remove_duplicates = (
            input(
                "Remove exact duplicate rows? [y/N]: "
            ).strip().lower() == "y"
        )

        if not remove_duplicates:

            raise ValueError(
                "Review duplicates before continuing; "
                "original data unchanged"
            )

    feature_mode = select_feature_mode()

    positive_label = None

    objective = "F1"

    if problem_type == "binary_classification":

        labels = sorted(
            df[target].dropna().unique().tolist()
        )

        if len(labels) != 2:

            raise ValueError(
                "Binary classification requires two classes"
            )

        print("\n===== POSITIVE CLASS SELECTION =====")

        for i, label in enumerate(labels, 1):

            print(f"{i}. {label}")

        default = "2" if labels == [0, 1] else ""

        choice = input(
            "Select positive class number"
            + (" [2]: " if default else ": ")
        ).strip() or default

        if choice not in ("1", "2"):

            raise ValueError(
                "Select a valid positive class"
            )

        positive_label = labels[int(choice) - 1]

        objective = input(
            "Objective F1 or F2 [F1]: "
        ).strip().upper() or "F1"

    elif problem_type == "regression":

        objective = input(
            "Objective RMSE or MAE [RMSE]: "
        ).strip().upper() or "RMSE"

    print("\n===== OPTIMIZATION SETTINGS =====")

    print("1: Quick test")
    print("2: Lightweight")
    print("4: Standard")
    print("8: Extended")

    max_budget = int(
        input(
            "Maximum configuration budget [4]: "
        ).strip() or "4"
    )

    if not 1 <= max_budget <= 8:

        raise ValueError(
            "Choose a budget from 1 to 8"
        )

    max_iterations = int(
        input(
            "Maximum optimization iterations [3]: "
        ).strip() or "3"
    )

    if not 1 <= max_iterations <= 4:

        raise ValueError(
            "Choose between 1 and 4 iterations"
        )

    def confirm_final_test():

        return input(
            "\nFreeze model and evaluate held-out test data? "
            "[y/N]: "
        ).strip().lower() == "y"

    report = run_agentic_workflow(
        dataset=df,
        target_column=target,
        problem_type=problem_type,
        excluded_columns=excluded,
        feature_mode=feature_mode,
        positive_label=positive_label,
        objective=objective,
        remove_duplicates=remove_duplicates,
        max_iterations=max_iterations,
        initial_budget=1,
        max_budget=max_budget,
        evaluate_test=confirm_final_test
    )

    print("\n===== FINAL AGENTIC REPORT =====")

    print(
        "Selected Model:",
        report["best_configuration"]["model"]
    )

    print(
        "Best Score:",
        report["best_score"]
    )

    print(
        "Iterations:",
        report["iterations"]
    )

    print(
        "Beats Dummy Baseline:",
        report["beats_dummy"]
    )

    print(
        "Stop Reason:",
        report["stop_reason"]
    )

    print("\nValidation Results:")

    display_report({
        key: value
        for key, value in report["validation_results"].items()
        if key != "Classification_Report"
    })

    print("\n===== EXPERIMENT HISTORY =====")

    for experiment in report["experiment_history"]:

        print(
            "Iteration:", experiment["iteration"],
            "| Model:", experiment["model"],
            "| Score:", experiment["selection_score"]
        )

    print(
        "\nSaved Model:",
        report["model_path"]
    )

    return report


def run_clustering(df):

    print("\n===== CLUSTERING DATA PREPARATION =====")

    excluded_columns = select_excluded_columns(df)

    X = df.drop(
        columns=excluded_columns
    ).copy()

    if X.shape[1] == 0:

        raise ValueError(
            "No input features remaining"
        )

    print("\nSelected Features:")
    print(X.columns.tolist())

    print("\nDataset Shape:", X.shape)

    print("\n===== CLUSTERING EDA =====")

    display_report(
        perform_eda(X)
    )

    feature_mode = select_feature_mode()

    result = run_clustering_workflow(
        X=X,
        feature_mode=feature_mode,
        max_clusters=8,
        model_path="outputs/clustering/application_model.joblib",
        batch_size=1000
    )

    if result["status"] != "completed":

        print(
            "\nNo eligible clustering model found."
        )

        return result

    print("\n===== FINAL CLUSTERING REPORT =====")

    print(
        "Best Model:",
        result["best_model_name"]
    )

    print(
        "Best Parameters:",
        result["best_parameters"]
    )

    print(
        "Training Records:",
        result["training_records"]
    )

    print(
        "Processed Records:",
        result["processed_records"]
    )

    print("\nTop 10 Configurations:")

    print(
        result["optimization"]["leaderboard"]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Model Metrics:")

    for key, value in result["optimization"]["best_result"].items():

        print(key, ":", value)

    if result["stability"] is not None:

        print("\nMean Stability ARI:")

        print(
            round(
                result["stability"]["Mean_ARI"],
                4
            )
        )

    print("\nCluster Summary:")

    print(
        result["profile"]["cluster_summary"]
        .round(2)
    )

    print("\nClustered Dataset Preview:")

    print(
        result["profile"]["clustered_data"]
        .head()
    )

    print(
        "\nSaved Model:",
        result["model_path"]
    )

    return result


def main():

    print("Agentic AI Data Scientist V2")

    df = select_data_source()

    print("\nDataset loaded successfully!")

    print(
        "\nDataset Shape:",
        df.shape
    )

    print("\n===== DATA VALIDATION REPORT =====")

    display_report(
        validate_data(df)
    )

    print("\nData validation completed!")

    problem_report = select_problem(df)

    if problem_report["problem_type"] == "clustering":

        return run_clustering(df)

    print("\n===== ML WORKFLOW SELECTION =====")

    print("1. Agentic AI workflow")
    print("2. Standard automated ML workflow")

    workflow = input(
        "Select workflow [1]: "
    ).strip() or "1"

    if workflow == "1":

        return run_agentic_learning(
            df,
            problem_report
        )

    elif workflow == "2":

        return run_supervised_learning(
            df,
            problem_report
        )

    else:

        raise ValueError(
            "Invalid workflow selection"
        )


def cli():

    parser = argparse.ArgumentParser(
        description="Agentic AI Data Scientist V2"
    )

    parser.add_argument(
        "--predict",
        metavar="MODEL",
        help="Trusted saved supervised model"
    )

    parser.add_argument(
        "--input",
        metavar="CSV",
        help="CSV containing the original model input features"
    )

    parser.add_argument(
        "--output",
        metavar="CSV",
        help="Prediction output path"
    )

    args = parser.parse_args()

    if args.predict:

        if not args.input or not args.output:

            parser.error(
                "--predict requires --input and --output"
            )

        bundle = load_supervised_model(
            args.predict
        )

        X = pd.read_csv(args.input)

        result = predict_supervised(
            bundle,
            X
        )

        result.to_csv(
            args.output,
            index=False
        )

        print(
            result.head().to_string(index=False)
        )

        print(
            "Predictions saved:",
            args.output
        )

    else:

        main()


if __name__ == "__main__":

    cli()