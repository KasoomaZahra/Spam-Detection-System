"""Model evaluation metrics and reporting."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score

import config


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Return standard classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=config.LABEL_SPAM),
        "recall": recall_score(y_true, y_pred, pos_label=config.LABEL_SPAM),
        "f1_score": f1_score(y_true, y_pred, pos_label=config.LABEL_SPAM),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(
                (y_true == config.LABEL_SPAM).astype(int), y_proba
            )
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def _spam_scorers():
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=config.LABEL_SPAM),
        "recall": make_scorer(recall_score, pos_label=config.LABEL_SPAM),
        "f1": make_scorer(f1_score, pos_label=config.LABEL_SPAM),
    }


def cross_validate_model(model, X, y, cv: int = None) -> dict:
    """Run k-fold cross-validation; return mean/std for key scores."""
    cv = cv or config.CV_FOLDS
    results = {}
    for metric, scorer in _spam_scorers().items():
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        results[f"cv_{metric}_mean"] = scores.mean()
        results[f"cv_{metric}_std"] = scores.std()
    return results


def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    """Aggregate model results into a comparison DataFrame."""
    return pd.DataFrame(results).sort_values("f1_score", ascending=False)


def get_classification_report(y_true, y_pred) -> str:
    return classification_report(
        y_true, y_pred, target_names=[config.LABEL_HAM, config.LABEL_SPAM]
    )


def get_confusion_matrix(y_true, y_pred):
    labels = [config.LABEL_HAM, config.LABEL_SPAM]
    return confusion_matrix(y_true, y_pred, labels=labels), labels


def get_roc_data(y_true, y_proba):
    y_binary = (y_true == config.LABEL_SPAM).astype(int)
    fpr, tpr, _ = roc_curve(y_binary, y_proba)
    auc = roc_auc_score(y_binary, y_proba)
    return fpr, tpr, auc
