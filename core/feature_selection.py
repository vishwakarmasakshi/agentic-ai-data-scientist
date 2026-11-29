from sklearn.feature_selection import (
    SelectPercentile,
    f_classif,
    f_regression
)

from sklearn.pipeline import Pipeline


def add_feature_selection(
    pipeline,
    problem_type,
    percentile=100
):

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected sklearn Pipeline")

    if not 1 <= percentile <= 100:
        raise ValueError(
            "Percentile must be between 1 and 100"
        )

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        score_function = f_classif

    elif problem_type == "regression":

        score_function = f_regression

    else:

        raise ValueError("Unsupported problem type")

    if pipeline.steps[-1][0] != "model":
        raise ValueError(
            "The final pipeline step must be model"
        )

    if "selector" in pipeline.named_steps:
        raise ValueError(
            "Pipeline already contains feature selection"
        )

    if percentile == 100:

        selector = "passthrough"

    else:

        selector = SelectPercentile(
            score_func=score_function,
            percentile=percentile
        )

    return Pipeline([

        *pipeline.steps[:-1],

        ("selector", selector),

        pipeline.steps[-1]

    ])


def get_selected_features(pipeline):

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    selector = pipeline.named_steps.get(
        "selector",
        "passthrough"
    )

    if isinstance(selector, str):

        if selector == "passthrough":
            return feature_names.tolist()

    return feature_names[
        selector.get_support()
    ].tolist()