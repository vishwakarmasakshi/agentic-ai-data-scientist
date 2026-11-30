"""Persist complete fitted pipelines and predict with the frozen decision rule."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted


def _check_bundle(bundle):
    required = {'pipeline', 'problem_type', 'feature_columns', 'configuration'}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError('Invalid supervised model bundle')
    check_is_fitted(bundle['pipeline'])
    return bundle


def save_supervised_model(bundle, file_path):
    _check_bundle(bundle)
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_supervised_model(file_path):
    """Only load trusted local model files; joblib can execute code."""
    return _check_bundle(joblib.load(Path(file_path)))


def predict_supervised(bundle, X, batch_size=1000):
    _check_bundle(bundle)
    if not isinstance(X, pd.DataFrame) or X.empty or X.columns.has_duplicates:
        raise ValueError('Expected a nonempty DataFrame with unique columns')
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('Invalid batch size')
    expected = bundle['feature_columns']
    missing = [c for c in expected if c not in X]
    extra = [c for c in X if c not in expected]
    if missing or extra:
        raise ValueError(f'Missing columns: {missing}; unexpected columns: {extra}')
    X = X.loc[:, expected]
    for col in bundle.get('numeric_columns', []):
        if not pd.api.types.is_numeric_dtype(X[col]):
            raise ValueError(f'Expected numeric values in {col}')
    model = bundle['pipeline']
    problem = bundle['problem_type']
    labels = bundle.get('class_labels')
    frames = []
    for start in range(0, len(X), batch_size):
        batch = X.iloc[start:start + batch_size]
        output = pd.DataFrame(index=batch.index)
        if problem == 'binary_classification':
            if not np.array_equal(model.classes_, [0, 1]):
                raise ValueError('Unexpected binary class ordering')
            score = model.predict_proba(batch)[:, 1]
            threshold = bundle['configuration']['threshold']
            if not np.isfinite(score).all() or not 0 <= threshold <= 1:
                raise ValueError('Invalid probability or threshold')
            pred = (score >= threshold).astype(int)
            output['Prediction'] = np.asarray(labels)[pred] if labels is not None else pred
            output['Positive_Class_Score'] = score
        elif problem == 'multiclass_classification':
            pred = model.predict(batch).astype(int)
            encoder = bundle.get('label_encoder')
            output['Prediction'] = encoder.inverse_transform(pred) if encoder is not None else np.asarray(labels)[pred]
        elif problem == 'regression':
            pred = model.predict(batch)
            if not np.isfinite(pred).all():
                raise ValueError('Non-finite prediction')
            output['Prediction'] = pred
        else:
            raise ValueError('Unsupported problem type')
        frames.append(output)
    return pd.concat(frames)
