import json
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"

RUN_TYPES = {
    "agentic": "Agentic ML",
    "supervised": "Standard ML",
    "clustering": "Clustering"
}

ALLOWED_EXTENSIONS = {
    ".json",
    ".csv",
    ".md",
    ".png"
}


def read_json(path):

    with path.open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def discover_runs():

    runs = []

    for folder, category in RUN_TYPES.items():

        root = OUTPUTS_DIR / folder

        if not root.is_dir():
            continue

        for run_dir in root.glob("run_*"):

            if not run_dir.is_dir():
                continue

            if not run_dir.resolve().is_relative_to(
                root.resolve()
            ):
                continue

            summary_path = run_dir / "summary.json"

            model_path = run_dir / "model.joblib"

            if not (
                summary_path.is_file()
                or model_path.is_file()
            ):
                continue

            summary = {}

            if summary_path.is_file():

                try:

                    summary = read_json(summary_path)

                except (OSError, ValueError):

                    summary = {}

            configuration = {}

            config_path = (
                run_dir / "configuration.json"
            )

            if config_path.is_file():

                try:

                    configuration = read_json(
                        config_path
                    )

                except (OSError, ValueError):

                    configuration = {}

            model_name = summary.get(
                "best_model"
            ) or configuration.get(
                "model"
            ) or "Not recorded"

            if not isinstance(model_name, str):

                model_name = "Not recorded"

            runs.append({
                "run_id": run_dir.name,

                "category": category,

                "model": model_name,

                "run_dir": run_dir,

                "modified": run_dir.stat().st_mtime,

                "model_available": model_path.is_file(),

                "summary_available": summary_path.is_file()
            })

    runs.sort(
        key=lambda item: item["modified"],
        reverse=True
    )

    return runs


def discover_artifacts(run_dir):

    artifacts = []

    for path in run_dir.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        if not path.resolve().is_relative_to(
            run_dir.resolve()
        ):
            continue

        artifacts.append(path)

    return sorted(
        artifacts,
        key=lambda path: str(
            path.relative_to(run_dir)
        )
    )


def show_json_report(path):

    data = read_json(path)

    st.code(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        language="json"
    )


def show_csv_report(path):

    report = pd.read_csv(
        path,
        nrows=100
    )

    st.dataframe(
        report,
        hide_index=True
    )

    st.caption(
        "Showing up to 100 records. "
        "The download contains the original report."
    )


def show_artifact(path):

    extension = path.suffix.lower()

    if extension == ".json":

        show_json_report(path)

    elif extension == ".csv":

        show_csv_report(path)

    elif extension == ".md":

        st.markdown(
            path.read_text(
                encoding="utf-8"
            )
        )

    elif extension == ".png":

        st.image(str(path))

    mime_types = {
        ".json": "application/json",
        ".csv": "text/csv",
        ".md": "text/markdown",
        ".png": "image/png"
    }

    if path.stat().st_size <= 20 * 1024 ** 2:

        st.download_button(
            "Download Selected Report",

            data=path.read_bytes(),

            file_name=path.name,

            mime=mime_types[extension],

            key="history_report_download"
        )

    else:

        st.warning(
            "This report exceeds the dashboard "
            "download limit of 20 MB."
        )


def show_run_details(run):

    run_dir = run["run_dir"]

    st.subheader("Experiment Details")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Model",
        run["model"]
    )

    col2.metric(
        "Workflow",
        run["category"]
    )

    col3.metric(
        "Saved Model",
        "Available"
        if run["model_available"]
        else "Not available"
    )

    st.write(
        "Run ID:",
        run["run_id"]
    )

    summary_path = run_dir / "summary.json"

    if summary_path.is_file():

        with st.expander(
            "Experiment Summary",
            expanded=True
        ):

            show_json_report(summary_path)

    validation_path = (
        run_dir / "validation.json"
    )

    if validation_path.is_file():

        with st.expander(
            "Validation Performance"
        ):

            show_json_report(validation_path)

            st.caption(
                "Validation metrics are not "
                "final held-out test metrics."
            )

    final_test_path = (
        run_dir / "final_test.json"
    )

    if final_test_path.is_file():

        with st.expander(
            "Final Test Performance"
        ):

            show_json_report(final_test_path)

    elif run["category"] != "Clustering":

        st.info(
            "No final test report is available "
            "for this experiment."
        )

    artifacts = discover_artifacts(run_dir)

    st.divider()

    st.subheader("Saved Reports and Visualizations")

    st.metric(
        "Available Report Files",
        len(artifacts)
    )

    if not artifacts:

        st.info(
            "No supported report files found."
        )

        return

    selected_artifact = st.selectbox(
        "Select Report",

        options=artifacts,

        format_func=lambda path: str(
            path.relative_to(run_dir)
        ),

        key=f"history_artifact_{run['category']}_{run['run_id']}"
    )

    try:

        show_artifact(selected_artifact)

    except Exception as error:

        st.error(
            f"Unable to display report: {error}"
        )

    st.caption(
        f"Experiment directory: {run_dir}"
    )


def show_model_history():

    st.title("Model History and Reports")

    st.write(
        "Explore previously saved machine learning "
        "experiments without retraining."
    )

    runs = discover_runs()

    if not runs:

        st.warning(
            "No saved experiments found. "
            "Train a model first."
        )

        return

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Agentic ML Runs",
        sum(
            run["category"] == "Agentic ML"
            for run in runs
        )
    )

    col2.metric(
        "Standard ML Runs",
        sum(
            run["category"] == "Standard ML"
            for run in runs
        )
    )

    col3.metric(
        "Clustering Runs",
        sum(
            run["category"] == "Clustering"
            for run in runs
        )
    )

    selected_category = st.selectbox(
        "Filter Experiment Type",
        [
            "All",
            "Agentic ML",
            "Standard ML",
            "Clustering"
        ]
    )

    filtered = [
        run
        for run in runs
        if selected_category == "All"
        or run["category"] == selected_category
    ]

    if not filtered:

        st.info(
            "No experiments match the filter."
        )

        return

    overview = pd.DataFrame([
        {
            "Run ID": run["run_id"],

            "Workflow": run["category"],

            "Model": run["model"],

            "Saved Model": (
                "Available"
                if run["model_available"]
                else "Not available"
            )
        }
        for run in filtered
    ])

    st.subheader("Experiment History")

    st.dataframe(
        overview,
        hide_index=True
    )

    selected_index = st.selectbox(
        "Select Experiment",

        options=list(range(len(filtered))),

        format_func=lambda index: (
            filtered[index]["run_id"]
            + " | "
            + filtered[index]["category"]
            + " | "
            + filtered[index]["model"]
        )
    )

    try:

        show_run_details(
            filtered[selected_index]
        )

    except Exception as error:

        st.error(
            f"Unable to open experiment: {error}"
        )