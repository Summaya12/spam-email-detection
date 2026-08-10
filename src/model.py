"""
=========================================================
Spam Email Detection System

Machine Learning Model Module

Author : Your Name
=========================================================
"""

from pathlib import Path
import joblib

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import MODEL_PATH, RANDOM_STATE


class SpamClassifier:
    """
    Train, save, load and use ML models
    for spam email detection.
    """

    def __init__(self, model_name="naive_bayes"):

        self.model_name = model_name.lower()
        self.model = self._initialize_model()

    # ---------------------------------------------------
    # Model Selection
    # ---------------------------------------------------

    def _initialize_model(self):

        if self.model_name == "naive_bayes":

            return MultinomialNB()

        elif self.model_name == "logistic_regression":

            return LogisticRegression(
                random_state=RANDOM_STATE,
                max_iter=1000
            )

        elif self.model_name == "random_forest":

            return RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE
            )

        else:

            raise ValueError(
                f"Unsupported model: {self.model_name}"
            )

    # ---------------------------------------------------
    # Train Model
    # ---------------------------------------------------

    def train(self, X_train, y_train):

        print("=" * 60)
        print("Training Started...")
        print("=" * 60)

        self.model.fit(X_train, y_train)

        print("Training Completed Successfully.")
        print("=" * 60)

    # ---------------------------------------------------
    # Prediction
    # ---------------------------------------------------

    def predict(self, X):

        return self.model.predict(X)

    # ---------------------------------------------------
    # Prediction Probability
    # ---------------------------------------------------

    def predict_probability(self, X):

        if hasattr(self.model, "predict_proba"):

            return self.model.predict_proba(X)

        return None

    # ---------------------------------------------------
    # Save Model
    # ---------------------------------------------------

    def save_model(self):

        Path(MODEL_PATH).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.model,
            MODEL_PATH
        )

        print("=" * 60)
        print("Model Saved Successfully")
        print(MODEL_PATH)
        print("=" * 60)

    # ---------------------------------------------------
    # Load Model
    # ---------------------------------------------------

    @staticmethod
    def load_model():

        if not Path(MODEL_PATH).exists():

            raise FileNotFoundError(
                "Model not found.\n"
                "Please train the model first."
            )

        model = joblib.load(MODEL_PATH)

        print("=" * 60)
        print("Model Loaded Successfully")
        print("=" * 60)

        return model

    # ---------------------------------------------------
    # Model Information
    # ---------------------------------------------------

    def model_summary(self):

        print("=" * 60)
        print("MODEL INFORMATION")
        print("=" * 60)

        print(f"Selected Model : {self.model_name}")
        print(f"Estimator      : {self.model}")

        print("=" * 60)


# -------------------------------------------------------
# Testing
# -------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Available Models")
    print("=" * 60)

    models = [
        "naive_bayes",
        "logistic_regression",
        "random_forest"
    ]

    for model_name in models:

        classifier = SpamClassifier(model_name)

        classifier.model_summary()