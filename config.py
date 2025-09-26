# ==============================================================================
# CONFIGURATION SETTINGS FOR PYTHON ML EXAMPLES
# ==============================================================================

import os

# --- General Settings ---
# Project name and version
PROJECT_NAME = "Python ML Examples"
VERSION = "1.0.0"

# --- Environment Settings ---
# Set 'development', 'staging', or 'production'
ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')

# --- Path Settings ---
# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data and results paths
DATA_PATH = os.path.join(BASE_DIR, 'data')
RESULTS_PATH = os.path.join(BASE_DIR, 'results')

# Create directories if they don't exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)

# --- Model Parameters ---
# Global random state for reproducibility
RANDOM_STATE = 42

# Train-test split ratio
TEST_SIZE = 0.2

# Cross-validation folds
CV_FOLDS = 5

# --- Plotting & Visualization ---
# Whether to save plots to disk
SAVE_PLOTS = True

# Directory to save plots
PLOT_DIR = os.path.join(RESULTS_PATH, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

# Plot resolution (dots per inch)
DPI = 300

# Default figure size
FIG_SIZE = (10, 6)

# --- Logging Configuration ---
# Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL = "INFO"

# Log file name
LOG_FILE = os.path.join(BASE_DIR, 'logs', 'app.log')
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

# --- Dataset Specifics ---
# You can add specific configurations for each dataset
WINE_DATASET = {
    'url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data',
    'feature_names': [
        'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium',
        'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins',
        'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline'
    ]
}

HOUSING_DATASET = {
    'name': 'California Housing'
}

# --- Feature Engineering ---
# Example: features to drop or create
FEATURES_TO_DROP = ['unnecessary_feature']

# --- Production Settings ---
# Settings for when ENVIRONMENT is 'production'
if ENVIRONMENT == 'production':
    LOG_LEVEL = "WARNING"
    SAVE_PLOTS = False

print(f"Configuration loaded for '{ENVIRONMENT}' environment.")