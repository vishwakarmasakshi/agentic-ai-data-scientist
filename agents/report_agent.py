import json
import math
import pandas as pd

from pathlib import Path


def read_json(path, required=True):

    path = Path(path)

    if not path.exists():

        if required:
            raise FileNotFoundError(str(path))

        return None

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def format_value(value):

    if value is None:
        return "Not available"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):

        if not math.isfinite(value):
            return "Not available"

        return f"{value:.4f}"

    return str(value)


def report_agent(model_path):

    print("\n===== AUTOMATED REPORT AGENT =====")

    model_path = Path(model_path)

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    run_dir = model_path.parent

    summary = read_json(
        run_dir / "summary.json"
    )

    configuration = read_json(
        run_dir / "configuration.json"
    )

    validation = read_json(
        run_dir / "validation.json"
    )

    history = read_json(
        run_dir / "experiment_history.json"
    )

    final_test = read_json(
        run_dir / "final_test.json",
        required=False
    )

    explanation_root = (
        run_dir / "explainability"
    )

    explanation_paths = sorted(
        explanation_root.rglob("shap_summary.json")
    )

    lines = [
        "# Agentic AI Data Scientist",
        "",
        "## Automated Machine Learning Report",
        "",
        f"Run ID: {run_dir.name}",
        "",
        "## 1. Model Summary",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Selected Model | {configuration['model']} |",
        f"| Objective | {summary['objective']} |",
        f"| Best Selection Score | {format_value(summary['best_score'])} |",
        f"| Iterations | {summary['iterations']} |",
        f"| Beats Dummy Baseline | {format_value(summary.get('beats_dummy'))} |",
        f"| Stop Reason | {summary['stop_reason']} |",
        "",
        "## 2. Selected Configuration",
        "",
        "```json",
        json.dumps(configuration, indent=2),
        "```",
        "",
        "## 3. Validation Performance",
        "",
        "| Metric | Value |",
        "|---|---|"
    ]

    for key, value in validation.items():

        if key == "Test_Samples":

            lines.append(
                f"| Validation Samples | {value} |"
            )

        elif isinstance(value, (int, float)):

            lines.append(
                f"| {key} | {format_value(value)} |"
            )

    if "Confusion_Matrix" in validation:

        lines.extend([
            "",
            "### Validation Confusion Matrix",
            "",
            "```text",
            str(validation["Confusion_Matrix"]),
            "```"
        ])

    lines.extend([
        "",
        "## 4. Optimization History",
        "",
        "| Iteration | Model | Score | Improvement |",
        "|---|---|---|---|"
    ])

    for experiment in history:

        lines.append(
            f"| {experiment['iteration']} "
            f"| {experiment['model']} "
            f"| {format_value(experiment['selection_score'])} "
            f"| {format_value(experiment.get('improvement'))} |"
        )

    lines.extend([
        "",
        "## 5. Explainability Analysis",
        ""
    ])

    for metadata_path in explanation_paths:

        metadata = read_json(metadata_path)

        explanation_dir = metadata_path.parent

        importance_path = (
            explanation_dir / "feature_importance.csv"
        )

        if not importance_path.exists():
            continue

        importance = pd.read_csv(importance_path)

        lines.extend([
            f"### {metadata['output_name']}",
            "",
            f"Background samples: {metadata['background_samples']}",
            "",
            f"Explained samples: {metadata['explained_samples']}",
            "",
            f"Additivity verified: {format_value(metadata['additivity_verified'])}",
            "",
            "#### Global Feature Importance",
            "",
            "| Feature | Mean Absolute SHAP |",
            "|---|---|"
        ])

        for _, row in importance.head(10).iterrows():

            lines.append(
                f"| {row['Feature']} "
                f"| {format_value(float(row['Mean_Absolute_SHAP']))} |"
            )

        lines.extend([
            "",
            "#### Local Prediction Explanation",
            "",
            f"Base value: {format_value(metadata['expected_value'])}",
            "",
            f"Predicted value: {format_value(metadata['predicted_value'])}",
            "",
            f"Reconstructed value: {format_value(metadata['reconstructed_value'])}",
            ""
        ])

        for filename, title in [
            ("shap_importance.png", "Feature Importance"),
            ("shap_summary.png", "SHAP Summary"),
            ("local_explanation.png", "Local Explanation")
        ]:

            image_path = explanation_dir / filename

            if image_path.exists():

                relative_path = image_path.relative_to(
                    run_dir
                ).as_posix()

                lines.extend([
                    f"#### {title}",
                    "",
                    f"![{title}]({relative_path})",
                    ""
                ])

    if not explanation_paths:

        lines.extend([
            "Explainability results are not available.",
            ""
        ])

    lines.extend([
        "",
        "## 6. Final Test Evaluation",
        ""
    ])

    if final_test is None:

        lines.append(
            "Final held-out test evaluation was not performed."
        )

    else:

        lines.extend([
            "| Metric | Value |",
            "|---|---|"
        ])

        for key, value in final_test.items():

            if isinstance(value, (int, float)):

                lines.append(
                    f"| {key} | {format_value(value)} |"
                )

    lines.extend([
        "",
        "## 7. Limitations and Recommendations",
        "",
        "- Validation results must not be treated as final test results.",
        "- Model performance depends on dataset quality and representativeness.",
        "- SHAP explains model behavior, not causal relationships.",
        "- Sample-based SHAP importance may vary with the selected background and explanation records.",
        "- Monitor data drift before deploying the model in production."
    ])

    if summary.get("beats_dummy") is not True:

        lines.append(
            "- Improvement over the baseline has not been established."
        )

    if final_test is None:

        lines.append(
            "- Final generalization performance has not been established in this run."
        )

    if not explanation_paths:

        lines.append(
            "- Generate explainability results before making feature-level interpretations."
        )

    lines.extend([
        "",
        "## 8. Saved Artifacts",
        ""
    ])

    for path in sorted(run_dir.rglob("*")):

        if path.is_file() and path.name != "report.md":

            relative_path = path.relative_to(
                run_dir
            ).as_posix()

            lines.append(f"- `{relative_path}`")

    report_path = run_dir / "report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(
        "Selected Model:",
        configuration["model"]
    )

    print(
        "Optimization Iterations:",
        summary["iterations"]
    )

    print(
        "Final Evaluation Available:",
        final_test is not None
    )

    print(
        "Explainability Reports:",
        len(explanation_paths)
    )

    print(
        "Report Saved:",
        report_path
    )

    return {
        "status": "completed",
        "model_name": configuration["model"],
        "report_path": str(report_path),
        "final_test_available": final_test is not None,
        "explanation_reports": len(explanation_paths)
    }