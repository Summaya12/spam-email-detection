"""
=========================================================
Spam Email Detection System

Model Evaluation Module

Author : Your Name
Project : Spam Email Detection using Machine Learning
=========================================================
"""

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score
)


class ModelEvaluator:
    """
    Evaluate Machine Learning Model Performance.
    """

    def __init__(self, model):

        self.model = model

    # -------------------------------------------------
    # Accuracy
    # -------------------------------------------------

    def accuracy(self, y_true, y_pred):

        score = accuracy_score(
            y_true,
            y_pred
        )

        print(f"Accuracy : {score:.4f}")

        return score

    # -------------------------------------------------
    # Precision
    # -------------------------------------------------

    def precision(self, y_true, y_pred):

        score = precision_score(
            y_true,
            y_pred
        )

        print(f"Precision : {score:.4f}")

        return score

    # -------------------------------------------------
    # Recall
    # -------------------------------------------------

    def recall(self, y_true, y_pred):

        score = recall_score(
            y_true,
            y_pred
        )

        print(f"Recall : {score:.4f}")

        return score

    # -------------------------------------------------
    # F1 Score
    # -------------------------------------------------

    def f1(self, y_true, y_pred):

        score = f1_score(
            y_true,
            y_pred
        )

        print(f"F1 Score : {score:.4f}")

        return score

    # -------------------------------------------------
    # Classification Report
    # -------------------------------------------------

    def report(self, y_true, y_pred):

        print("\n")

        print("=" * 60)

        print("CLASSIFICATION REPORT")

        print("=" * 60)

        print(
            classification_report(
                y_true,
                y_pred,
                target_names=[
                    "Ham",
                    "Spam"
                ]
            )
        )
            # -------------------------------------------------
    # Confusion Matrix
    # -------------------------------------------------

    def confusion(self, y_true, y_pred):

        matrix = confusion_matrix(
            y_true,
            y_pred
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Ham",
                "Spam"
            ]
        )

        display.plot(
            cmap="Blues",
            values_format="d"
        )

        plt.title(
            "Spam Email Detection\nConfusion Matrix"
        )

        plt.tight_layout()

        plt.show()

    # -------------------------------------------------
    # ROC Curve
    # -------------------------------------------------

    def roc(self, X_test, y_true):

        if not hasattr(
            self.model,
            "predict_proba"
        ):

            print("ROC Curve is not available.")

            return

        probabilities = self.model.predict_proba(
            X_test
        )[:, 1]

        auc = roc_auc_score(
            y_true,
            probabilities
        )

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        plt.figure(figsize=(7,6))

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"AUC = {auc:.4f}"
        )

        plt.plot(
            [0,1],
            [0,1],
            linestyle="--"
        )

        plt.xlabel("False Positive Rate")

        plt.ylabel("True Positive Rate")

        plt.title("ROC Curve")

        plt.legend()

        plt.grid(True)

        plt.tight_layout()

        plt.show()

        print(f"ROC AUC Score : {auc:.4f}")
            # -------------------------------------------------
    # Complete Evaluation
    # -------------------------------------------------

    def evaluate(
        self,
        X_test,
        y_test
    ):

        predictions = self.model.predict(
            X_test
        )

        print("=" * 60)

        print("MODEL EVALUATION")

        print("=" * 60)

        self.accuracy(
            y_test,
            predictions
        )

        self.precision(
            y_test,
            predictions
        )

        self.recall(
            y_test,
            predictions
        )

        self.f1(
            y_test,
            predictions
        )

        self.report(
            y_test,
            predictions
        )

        self.confusion(
            y_test,
            predictions
        )

        self.roc(
            X_test,
            y_test
        )

        print("=" * 60)