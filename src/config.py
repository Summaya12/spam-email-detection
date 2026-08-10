"""
===========================================================
              SPAM EMAIL DETECTION
===========================================================

File:
    config.py

Purpose:
    Store all project paths and configuration settings.

===========================================================
"""

from pathlib import Path


# =========================================================
# PROJECT ROOT DIRECTORY
# =========================================================

BASE_DIR = Path(
    __file__
).resolve().parent.parent


# =========================================================
# PROJECT DIRECTORIES
# =========================================================

DATA_DIR = BASE_DIR / "data"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs"


# =========================================================
# DATASET FILE
# =========================================================

DATA_FILE = DATA_DIR / "spam.csv"


# =========================================================
# TRAINED MODEL FILE
# =========================================================

MODEL_FILE = (
    MODEL_DIR / "spam_email_model.pkl"
)


# =========================================================
# GRAPH FILES
# =========================================================

CONFUSION_MATRIX_FILE = (
    OUTPUT_DIR / "confusion_matrix.png"
)


CLASS_DISTRIBUTION_FILE = (
    OUTPUT_DIR / "class_distribution.png"
)


# =========================================================
# CREATE REQUIRED DIRECTORIES
# =========================================================

def create_directories():
    """
    Create required project directories
    if they do not already exist.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )