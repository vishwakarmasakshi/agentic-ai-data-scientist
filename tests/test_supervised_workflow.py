import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, load_diabetes, make_classification
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from core.supervised_workflow import run_supervised_workflow, evaluate_bundle
from core.supervised_prediction import save_supervised_model, load_supervised_model, predict_supervised
from core.classification_engine import calibrate_svm
from core.feature_selection import SafeSelectPercentile
from core.eda import perform_eda
from sklearn.feature_selection import f_classif
from sklearn.svm import SVC


@pytest.mark.parametrize('problem', ['binary_classification', 'multiclass_classification', 'regression'])
def test_workflow_roundtrip(problem, tmp_path):
    if problem == 'binary_classification':
        X, y = make_classification(n_samples=120, n_features=4, n_redundant=0, random_state=42)
        X = pd.DataFrame(X, columns=list('abcd'))
        y = pd.Series(np.where(y == 1, 'Left', 'Stayed'))
        positive = 'Left'
    elif problem == 'multiclass_classification':
        X, y = load_iris(return_X_y=True, as_frame=True)
        y = y.map({0: 'a', 1: 'b', 2: 'c'})
        positive = None
    else:
        X, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
        positive = None
    stratify = None if problem == 'regression' else y
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=.25, random_state=42, stratify=stratify)
    result = run_supervised_workflow(X_tr, y_tr, X_va, y_va, problem,
        positive_label=positive, n_splits=3, max_configs_per_model=1, percentiles=(100, 50))
    assert not result['failed_trials'], result['failed_trials']
    bundle = result['bundle']
    if problem == 'binary_classification':
        assert bundle['class_labels'] == ['Stayed', 'Left']
    sample = X_va.iloc[:8]
    before = predict_supervised(bundle, sample, batch_size=3)
    path = save_supervised_model(bundle, tmp_path / 'model.joblib')
    after = predict_supervised(load_supervised_model(path), sample[sample.columns[::-1]])
    pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=1e-6)
    with pytest.raises(ValueError, match='Missing columns'):
        predict_supervised(bundle, sample.iloc[:, 1:])
    assert evaluate_bundle(bundle, X_va, y_va)['Test_Samples'] == len(y_va)


def test_calibration_wraps_pipeline():
    pipeline = Pipeline([('model', SVC())])
    model = calibrate_svm(pipeline, [0, 0, 1, 1])
    assert isinstance(model, CalibratedClassifierCV)
    assert isinstance(model.estimator, Pipeline)
    assert model.cv.n_splits == 2


def test_narrow_feature_selection():
    selector = SafeSelectPercentile(score_func=f_classif, percentile=1)
    transformed = selector.fit_transform(np.arange(20).reshape(-1, 1), np.repeat([0, 1], 10))
    assert transformed.shape == (20, 1)


def test_binary_feature_not_outlier():
    report = perform_eda(pd.DataFrame({'indicator': [0]*19 + [1], 'age': np.arange(20)}))
    assert 'indicator' not in report['outliers'].index
