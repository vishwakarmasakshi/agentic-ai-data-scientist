"""Bounded train-only model search, fixed decision rule and validation report."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import fbeta_score
from core.classification_engine import calibrate_svm
from core.classification_optimizer import generate_configurations, build_classification_pipeline
from core.multiclass_optimizer import generate_multiclass_configurations, build_multiclass_pipeline
from core.regression_optimizer import generate_regression_configurations, build_regression_pipeline
from core.cross_validation import evaluate_cross_validation
from core.threshold_optimizer import optimize_threshold
from core.feature_selection import add_feature_selection
from core.feature_engineering import FeatureEngineer
from core.preprocessing import build_preprocessor
from core.final_evaluation import evaluate_final_classification, evaluate_final_regression


def _configurations(problem):
    if problem == 'regression':
        return [(n, p, 'none') for n, p in generate_regression_configurations()]
    if problem == 'binary_classification':
        configs = generate_configurations()
        for name, params in [('Logistic Regression', {'C': 1.0}),
                             ('Decision Tree', {'max_depth': 5}),
                             ('SVM', {'C': 1.0})]:
            configs.extend((name, params, w) for w in ('none', 'balanced'))
    else:
        configs = [(n, p, 'none') for n, p in generate_multiclass_configurations()]
        configs.append(('Decision Tree', {'max_depth': 5}, 'none'))
    return [('Dummy Classifier', {}, 'none')] + configs


def _build(problem, name, params, weighting, percentile, mode, y):
    if problem == 'regression':
        pipeline = build_regression_pipeline(name, params, mode)
    elif problem == 'binary_classification' and name in ('Random Forest', 'XGBoost'):
        pipeline = build_classification_pipeline(name, params, weighting, y, mode)
    elif problem == 'multiclass_classification' and name in ('Random Forest', 'XGBoost'):
        return build_multiclass_pipeline(name, params, mode, percentile)
    else:
        weight = 'balanced' if weighting == 'balanced' else None
        family = 'tree'
        if name == 'Dummy Classifier':
            estimator = DummyClassifier(strategy='most_frequent')
        elif name == 'Logistic Regression':
            estimator = LogisticRegression(**params, max_iter=1000, class_weight=weight, random_state=42)
            family = 'scaled'
        elif name == 'Decision Tree':
            estimator = DecisionTreeClassifier(**params, class_weight=weight, random_state=42)
        elif name == 'SVM':
            estimator = SVC(**params, class_weight=weight, random_state=42)
            family = 'scaled'
        else:
            raise ValueError(f'Unsupported model: {name}')
        pipeline = Pipeline([('features', FeatureEngineer(mode=mode)),
                             ('preprocessor', build_preprocessor(family)),
                             ('model', estimator)])
    pipeline = add_feature_selection(pipeline, problem, percentile)
    return calibrate_svm(pipeline, y, max_folds=3) if name == 'SVM' else pipeline


def encode_target(bundle, y):
    values = np.asarray(y)
    if values.ndim != 1 or pd.isna(values).any():
        raise ValueError('Invalid target values')
    if bundle['problem_type'] == 'regression':
        values = values.astype(float)
        if not np.isfinite(values).all():
            raise ValueError('Regression target must be finite')
        return values
    labels = bundle['class_labels']
    if not np.isin(values, labels).all():
        raise ValueError('Unknown target labels')
    return np.array([labels.index(v) for v in values], dtype=int)


def evaluate_bundle(bundle, X, y):
    """Evaluate a frozen fitted pipeline, never tune from these results."""
    y = encode_target(bundle, y)
    if bundle['problem_type'] == 'regression':
        return evaluate_final_regression(bundle['pipeline'], X, y)
    report = evaluate_final_classification(bundle['pipeline'], X, y, bundle['problem_type'],
                                           bundle['configuration']['threshold'] if bundle['problem_type'] == 'binary_classification' else 0.5)
    if bundle['problem_type'] == 'binary_classification':
        p = bundle['pipeline'].predict_proba(X)[:, 1]
        report['F2'] = float(fbeta_score(y, p >= bundle['configuration']['threshold'], beta=2, zero_division=0))
    report['Class_Labels'] = bundle['class_labels']
    return report


def run_supervised_workflow(X_train, y_train, X_val, y_val, problem_type,
                            feature_mode='none', percentiles=(100, 75, 50),
                            n_splits=5, max_configs_per_model=4,
                            positive_label=None, objective=None):
    if problem_type not in ('binary_classification', 'multiclass_classification', 'regression'):
        raise ValueError('Unsupported supervised problem')
    if not all(isinstance(x, pd.DataFrame) and not x.empty and not x.columns.has_duplicates for x in (X_train, X_val)):
        raise ValueError('Expected nonempty training and validation tables with unique columns')
    if list(X_train.columns) != list(X_val.columns):
        raise ValueError('Training and validation schemas differ')
    for X, y in ((X_train, y_train), (X_val, y_val)):
        if len(X) != len(y) or (isinstance(y, pd.Series) and not y.index.equals(X.index)):
            raise ValueError('Features and target are not aligned')
    if not isinstance(max_configs_per_model, int) or max_configs_per_model < 1:
        raise ValueError('Invalid configuration budget')
    percentiles = tuple(dict.fromkeys((100, *percentiles)))
    if any(not isinstance(p, int) or not 1 <= p <= 100 for p in percentiles):
        raise ValueError('Invalid feature percentiles')
    regression = problem_type == 'regression'
    binary = problem_type == 'binary_classification'
    objective = objective or ('RMSE' if regression else 'F1')
    if objective not in (('RMSE', 'MAE') if regression else ('F1', 'F2') if binary else ('F1',)):
        raise ValueError('Unsupported objective')
    bundle = {'problem_type': problem_type, 'feature_columns': X_train.columns.tolist(),
              'numeric_columns': X_train.select_dtypes(include=np.number).columns.tolist(),
              'class_labels': None, 'label_encoder': None}
    if not regression:
        if pd.isna(y_train).any():
            raise ValueError('Missing class labels')
        encoder = LabelEncoder().fit(y_train)
        labels = encoder.classes_.tolist()
        if binary:
            if len(labels) != 2:
                raise ValueError('Expected exactly two classes')
            if positive_label is None and labels == [0, 1]:
                positive_label = 1
            if positive_label not in labels:
                raise ValueError('Choose the positive class explicitly')
            labels = [v for v in labels if v != positive_label] + [positive_label]
        elif len(labels) < 3:
            raise ValueError('Expected at least three classes')
        else:
            bundle['label_encoder'] = encoder
        bundle['class_labels'] = labels
    y = encode_target(bundle, y_train)
    yv = encode_target(bundle, y_val)
    if not regression and set(yv) != set(y):
        raise ValueError('Validation must include every training class for ROC-AUC')
    n_splits = min(n_splits, len(y)//2 if regression else int(np.unique(y, return_counts=True)[1].min()))
    if n_splits < 2:
        raise ValueError('Too few records for cross-validation')
    configs = []
    counts = {}
    for name, params, weight in _configurations(problem_type):
        if counts.get(name, 0) < max_configs_per_model:
            configs.append((name, params, weight))
            counts[name] = counts.get(name, 0) + 1
    trials, failures = [], []
    for name, params, weight in configs:
        for percentile in ((100,) if name.startswith('Dummy') else percentiles):
            def factory(y_fold):
                return _build(problem_type, name, params, weight, percentile, feature_mode, y_fold)
            try:
                threshold = None
                if binary:
                    oof = np.full(len(y), np.nan)
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                    for tr, va in cv.split(X_train, y):
                        model = factory(y[tr])
                        model.fit(X_train.iloc[tr], y[tr])
                        oof[va] = model.predict_proba(X_train.iloc[va])[:, 1]
                    # Wide threshold range includes all-positive and near-all-negative rules.
                    table = optimize_threshold(y, oof, np.linspace(0, 1, 41))['leaderboard'].copy()
                    p, r = table['Precision'], table['Recall']
                    table['F2'] = (5*p*r/(4*p+r)).fillna(0)
                    best = table.sort_values([objective, 'Precision', 'Threshold'], ascending=False).iloc[0]
                    threshold = float(best['Threshold'])
                    metrics = {k: float(best[k]) for k in ('F1', 'F2', 'Precision', 'Recall', 'ROC_AUC')}
                    score = metrics[objective]
                else:
                    metrics = evaluate_cross_validation(X_train, y, factory, problem_type, n_splits)['summary']
                    score = metrics['Mean_'+objective]
                if not np.isfinite(score):
                    raise ValueError('Non-finite CV score')
                trials.append({'Model': name, 'Parameters': params.copy(), 'Weighting': weight,
                               'Percentile': percentile, 'Threshold': threshold, 'Selection_Score': float(score), **metrics})
                print(f'{name} / {weight} / {percentile}%: {objective}={score:.4f}')
            except Exception as exc:
                failures.append({'Model': name, 'Parameters': params.copy(), 'Weighting': weight,
                                 'Percentile': percentile, 'Error': str(exc)})
                print(f'Trial failed ({name}): {exc}')
    if not trials:
        raise RuntimeError(f'All trials failed: {failures}')
    leaderboard = pd.DataFrame(trials).sort_values(['Selection_Score', 'Percentile'], ascending=[regression, False], kind='stable').reset_index(drop=True)
    candidates = leaderboard[~leaderboard.Model.str.startswith('Dummy')]
    if candidates.empty:
        raise RuntimeError(f'No non-dummy candidate succeeded: {failures}')
    best = candidates.iloc[0].to_dict()
    baseline = leaderboard[leaderboard.Model.str.startswith('Dummy')]
    beats_dummy = None if baseline.empty else bool(best['Selection_Score'] < baseline.iloc[0]['Selection_Score'] if regression else best['Selection_Score'] > baseline.iloc[0]['Selection_Score'])
    pipeline = _build(problem_type, best['Model'], best['Parameters'], best['Weighting'], int(best['Percentile']), feature_mode, y)
    pipeline.fit(X_train, y)
    bundle['pipeline'] = pipeline
    bundle['configuration'] = {'model': best['Model'], 'parameters': best['Parameters'],
        'weighting': best['Weighting'], 'percentile': int(best['Percentile']),
        'threshold': float(best['Threshold']) if binary else None, 'feature_mode': feature_mode,
        'objective': objective, 'n_splits': n_splits}
    return {'leaderboard': leaderboard, 'best_configuration': best, 'bundle': bundle,
            'validation_results': evaluate_bundle(bundle, X_val, yv if regression else y_val),
            'failed_trials': failures, 'beats_dummy': beats_dummy}
