"""
=========================================================
Spam Email Detection System

Source Package Initialization

Author : Your Name
Project : Spam Email Detection using Machine Learning

Description:
This package contains all modules required for the
Spam Email Detection project, including:

- Configuration
- Data Loading
- Text Preprocessing
- Feature Engineering
- Model Training
- Model Evaluation
- Prediction

=========================================================
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your_email@example.com"

from .config import *
from .data_loader import DataLoader
from .preprocessing import TextPreprocessor
from .feature_engineering import FeatureEngineer
from .model import SpamClassifier

__all__ = [
    "DataLoader",
    "TextPreprocessor",
    "FeatureEngineer",
    "SpamClassifier",
]
