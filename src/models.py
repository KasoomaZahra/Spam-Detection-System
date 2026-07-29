"""Model definitions and training utilities."""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config


def get_model_configs(include_svm: bool = True) -> dict:
    """Return named model pipelines (vectorizer must be fit separately)."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
    }
    if include_svm:
        models["Linear SVM"] = LinearSVC(
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            max_iter=2000,
        )
    return models


def tune_logistic_regression(X_train, y_train, cv: int = None):
    """GridSearchCV for Logistic Regression hyperparameters."""
    cv = cv or config.CV_FOLDS
    param_grid = {
        "C": [0.1, 1.0, 10.0],
        "solver": ["lbfgs", "liblinear"],
        "penalty": ["l2"],
    }
    base = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )
    spam_f1 = make_scorer(f1_score, pos_label=config.LABEL_SPAM)
    search = GridSearchCV(
        base,
        param_grid,
        cv=cv,
        scoring=spam_f1,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, search.best_score_
