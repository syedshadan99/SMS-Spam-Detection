from pathlib import Path

RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FINAL_BUNDLE_PATH = ARTIFACTS_DIR / "final" / "bundle.joblib"
FINAL_CONFIG_PATH = ARTIFACTS_DIR / "final" / "final_config.json"
SPLIT_RATIOS = (0.70, 0.15, 0.15)
LOCAL_TEST_SIZE = 20
MIN_HOLDOUT_PER_CLASS = 6
LABEL_TO_INT = {"ham": 0, "spam": 1}
INT_TO_LABEL = {0: "ham", 1: "spam"}
CLEANERS = ("simple", "sms")
FEATURES = ("bow", "tfidf")
MODEL_TYPES = ("scratch_nb", "sklearn_nb", "logreg")
IMBALANCE_METHODS = ("none", "class_weight", "oversample")
DEFAULT_CLEANER = "sms"
DEFAULT_FEATURES = "bow"
THRESHOLD = 0.5
MAX_INPUT_CHARS = 2000
MIN_TOKEN_COUNT = 5
TOP_WORDS = 20
ALPHA_GRID = (0.1, 0.5, 1.0)
LOGREG_C_GRID = (0.1, 1.0, 10.0)
