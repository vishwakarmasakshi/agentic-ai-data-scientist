import numpy as np
import pandas as pd
import shap
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)


def explainability_agent(
    model_path,
    X_train,
    X_explain,
    background_size=20,
    explanation_size=10,
    nsamples=128,
    class_label=None
):

    print("\n===== UNIVERSAL SHAP EXPLAINABILITY AGENT =====")

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a DataFrame")

    if not isinstance(X_explain, pd.DataFrame):
        raise TypeError("X_explain must be a DataFrame")

    if X_train.empty or X_explain.empty:
        raise ValueError("Explanation data cannot be empty")

    if min(background_size, explanation_size, nsamples) < 1:
        raise ValueError("Sample limits must be positive")

    model_path = Path(model_path)

    bundle = load_supervised_model(model_path)

    problem_type = bundle["problem_type"]

    feature_names = bundle["feature_columns"]

    for dataframe in [X_train, X_explain]:

        if dataframe.columns.has_duplicates:
            raise ValueError("Duplicate feature names")

        if set(dataframe.columns) != set(feature_names):
            raise ValueError("Model feature columns do not match")

    X_train = X_train.loc[:, feature_names]

    X_explain = X_explain.loc[:, feature_names]

    if nsamples < 2 * len(feature_names):
        raise ValueError("Increase SHAP sample budget")

    background = X_train.sample(
        n=min(background_size, len(X_train)),
        random_state=42
    ).copy()

    explanation_data = X_explain.sample(
        n=min(explanation_size, len(X_explain)),
        random_state=42
    ).copy()

    combined = pd.concat(
        [background, explanation_data],
        ignore_index=True
    )

    value_maps = {}

    encoded_columns = []

    for column in feature_names:

        codes, unique_values = pd.factorize(
            combined[column],
            use_na_sentinel=False
        )

        value_maps[column] = unique_values

        encoded_columns.append(codes)

    encoded_data = np.column_stack(
        encoded_columns
    ).astype(float)

    encoded_background = encoded_data[
        :len(background)
    ]

    encoded_explanation = encoded_data[
        len(background):
    ]

    def decode(values):

        values = np.atleast_2d(
            np.asarray(values)
        )

        dataframe = {}

        for index, column in enumerate(feature_names):

            raw_codes = values[:, index]

            codes = np.rint(
                raw_codes
            ).astype(int)

            unique_values = value_maps[column]

            if (
                not np.allclose(raw_codes, codes)
                or np.any(codes < 0)
                or np.any(codes >= len(unique_values))
            ):
                raise ValueError("Invalid SHAP feature code")

            dataframe[column] = pd.Series(
                unique_values.take(codes),
                dtype=combined[column].dtype
            )

        return pd.DataFrame(
            dataframe,
            columns=feature_names
        )

    pd.testing.assert_frame_equal(
        decode(encoded_data),
        combined
    )

    pipeline = bundle["pipeline"]

    labels = bundle.get("class_labels")

    selected_class = None
    selected_index = None

    if problem_type == "binary_classification":

        selected_class = labels[1]

        output_name = (
            f"Probability of class {selected_class}"
        )

    elif problem_type == "multiclass_classification":

        if class_label is None:
            raise ValueError(
                f"Choose class_label from {labels}"
            )

        if class_label not in labels:
            raise ValueError("Invalid class label")

        selected_class = class_label

        selected_index = labels.index(
            selected_class
        )

        model_classes = list(
            pipeline.classes_
        )

        probability_column = model_classes.index(
            selected_index
        )

        output_name = (
            f"Probability of class {selected_class}"
        )

    elif problem_type == "regression":

        output_name = "Predicted target value"

    else:

        raise ValueError(
            "Unsupported explainability problem type"
        )

    def predict_output(dataframe):

        if problem_type == "binary_classification":

            predictions = predict_supervised(
                bundle,
                dataframe
            )

            return predictions[
                "Positive_Class_Score"
            ].to_numpy(dtype=float)

        elif problem_type == "multiclass_classification":

            probabilities = pipeline.predict_proba(
                dataframe
            )

            return probabilities[
                :, probability_column
            ].astype(float)

        else:

            predictions = predict_supervised(
                bundle,
                dataframe
            )

            return predictions[
                "Prediction"
            ].to_numpy(dtype=float)

    def prediction_function(values):

        dataframe = decode(values)

        return predict_output(dataframe)

    print("Problem Type:", problem_type)
    print("Explained Output:", output_name)
    print("Background Samples:", len(background))
    print("Explanation Samples:", len(explanation_data))
    print("Number of Features:", len(feature_names))

    predictions = predict_output(
        explanation_data
    )

    if not np.allclose(
        predictions,
        prediction_function(encoded_explanation)
    ):
        raise ValueError(
            "Feature decoding changed predictions"
        )

    print("\nCalculating SHAP values...")

    explainer = shap.KernelExplainer(
        prediction_function,
        encoded_background
    )

    shap_values = explainer.shap_values(
        encoded_explanation,
        nsamples=nsamples,
        l1_reg=0.0
    )

    shap_values = np.asarray(
        shap_values,
        dtype=float
    )

    expected_value = float(
        np.asarray(
            explainer.expected_value
        ).item()
    )

    if shap_values.shape != (
        len(explanation_data),
        len(feature_names)
    ):
        raise ValueError("Unexpected SHAP output shape")

    reconstructed_predictions = (
        expected_value
        + shap_values.sum(axis=1)
    )

    if not np.allclose(
        predictions,
        reconstructed_predictions,
        atol=1e-5,
        rtol=1e-6
    ):
        raise ValueError(
            "SHAP additivity verification failed"
        )

    importance = pd.DataFrame({
        "Feature": feature_names,

        "Mean_Absolute_SHAP":
            np.abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    output_dir = (
        model_path.parent / "explainability"
    )

    if problem_type == "multiclass_classification":

        output_dir = (
            output_dir / f"class_{selected_index}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False
    )

    pd.DataFrame(
        shap_values,
        columns=feature_names,
        index=explanation_data.index
    ).to_csv(
        output_dir / "shap_values.csv"
    )

    local_explanation = pd.DataFrame({
        "Feature": feature_names,

        "Feature_Value":
            explanation_data.iloc[0].values,

        "SHAP_Value":
            shap_values[0]
    })

    local_explanation.to_csv(
        output_dir / "local_explanation.csv",
        index=False
    )

    plot_data = importance.head(15).iloc[::-1]

    plt.figure(figsize=(9, 6))

    plt.barh(
        plot_data["Feature"],
        plot_data["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title("Global Feature Importance")
    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_importance.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    numeric_only = all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in explanation_data.dtypes
    )

    if numeric_only:

        shap.summary_plot(
            shap_values,
            explanation_data,
            show=False
        )

    else:

        shap.summary_plot(
            shap_values,
            feature_names=feature_names,
            show=False
        )

    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    local_plot = local_explanation.copy()

    local_plot["Absolute_SHAP"] = (
        local_plot["SHAP_Value"].abs()
    )

    local_plot = local_plot.sort_values(
        "Absolute_SHAP",
        ascending=False
    ).head(15).iloc[::-1]

    colors = [
        "#dc5268" if value > 0 else "#4788c7"
        for value in local_plot["SHAP_Value"]
    ]

    plt.figure(figsize=(9, 6))

    plt.barh(
        local_plot["Feature"],
        local_plot["SHAP_Value"],
        color=colors
    )

    plt.axvline(0, color="black")

    plt.xlabel("SHAP Contribution")
    plt.title("Local Prediction Explanation")
    plt.tight_layout()

    plt.savefig(
        output_dir / "local_explanation.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    metadata = {
        "problem_type": problem_type,
        "output_name": output_name,
        "selected_class": selected_class,
        "expected_value": expected_value,
        "predicted_value": float(predictions[0]),
        "reconstructed_value": float(
            reconstructed_predictions[0]
        ),
        "background_samples": len(background),
        "explained_samples": len(explanation_data),
        "number_of_features": len(feature_names),
        "additivity_verified": True
    }

    with (output_dir / "shap_summary.json").open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str,
            allow_nan=False
        )

    print("\n===== GLOBAL FEATURE IMPORTANCE =====")

    print(
        importance.round(6).to_string(index=False)
    )

    print("\n===== LOCAL EXPLANATION =====")

    print(
        local_explanation.round(6).to_string(index=False)
    )

    print("\nBase Value:", expected_value)

    print("Predicted Value:", predictions[0])

    print(
        "Reconstructed Value:",
        reconstructed_predictions[0]
    )

    print("SHAP Additivity: PASSED")

    print("Reports Saved:", output_dir)

    return {
        "status": "completed",

        "problem_type": problem_type,

        "output_name": output_name,

        "selected_class": selected_class,

        "feature_importance": importance,

        "shap_values": shap_values,

        "expected_value": expected_value,

        "local_explanation": local_explanation,

        "predictions": predictions,

        "explained_samples": len(explanation_data),

        "output_directory": str(output_dir)
    }