"""
===========================================================
              SPAM EMAIL DETECTION
===========================================================

File:
    utils.py

Purpose:
    Utility functions for generating and saving
    project visualizations.

Functions:
    save_confusion_matrix()
    save_class_distribution()

===========================================================
"""

from pathlib import Path

import matplotlib.pyplot as plt

import seaborn as sns

import pandas as pd


# =========================================================
# SAVE CONFUSION MATRIX
# =========================================================

def save_confusion_matrix(
    matrix,
    output_file
):
    """
    Create and save a confusion matrix heatmap.

    Parameters
    ----------
    matrix : array-like
        Confusion matrix values.

    output_file : str or Path
        Location where the graph will be saved.
    """

    # Convert output path to Path object
    output_file = Path(
        output_file
    )

    # Create parent directory if required
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create figure
    plt.figure(
        figsize=(7, 5)
    )

    # Create heatmap
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Ham",
            "Spam"
        ],
        yticklabels=[
            "Ham",
            "Spam"
        ]
    )

    # Add title
    plt.title(
        "Spam Email Detection - Confusion Matrix"
    )

    # Add X-axis label
    plt.xlabel(
        "Predicted Label"
    )

    # Add Y-axis label
    plt.ylabel(
        "Actual Label"
    )

    # Improve layout
    plt.tight_layout()

    # Save graph
    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    # Close figure
    plt.close()


# =========================================================
# SAVE CLASS DISTRIBUTION
# =========================================================

def save_class_distribution(
    labels,
    output_file
):
    """
    Create and save a class distribution bar chart.

    Parameters
    ----------
    labels : pandas Series
        Dataset labels.

    output_file : str or Path
        Location where the graph will be saved.
    """

    # Convert output path to Path object
    output_file = Path(
        output_file
    )

    # Create parent directory if required
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert labels to pandas Series
    labels = pd.Series(
        labels
    )

    # Count each class
    counts = labels.value_counts()

    # Create figure
    plt.figure(
        figsize=(7, 5)
    )

    # Create bar chart
    counts.plot(
        kind="bar"
    )

    # Add title
    plt.title(
        "Spam Email Dataset - Class Distribution"
    )

    # Add X-axis label
    plt.xlabel(
        "Email Class"
    )

    # Add Y-axis label
    plt.ylabel(
        "Number of Emails"
    )

    # Rotate labels
    plt.xticks(
        rotation=0
    )

    # Improve layout
    plt.tight_layout()

    # Save graph
    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    # Close figure
    plt.close()


# =========================================================
# TEST THIS FILE DIRECTLY
# =========================================================

if __name__ == "__main__":

    print(
        "utils.py loaded successfully."
    )

    print(
        "Available functions:"
    )

    print(
        "1. save_confusion_matrix()"
    )

    print(
        "2. save_class_distribution()"
    )