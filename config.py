"""Central configuration for the Spam Detection System."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATASET_FILENAME = "SMSSpamCollection"
DATASET_PATH = DATA_DIR / DATASET_FILENAME

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/"
    "smsspamcollection.zip"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Saved artifacts
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_comparison.csv"
COMPARISON_PLOT = ARTIFACTS_DIR / "model_comparison.png"
CONFUSION_MATRIX_PLOT = ARTIFACTS_DIR / "confusion_matrix_best.png"
CLASS_DIST_PLOT = ARTIFACTS_DIR / "class_distribution.png"
ROC_CURVE_PLOT = ARTIFACTS_DIR / "roc_curves.png"

LABEL_SPAM = "spam"
LABEL_HAM = "ham"
DISPLAY_SPAM = "Spam"
DISPLAY_HAM = "Not Spam"
