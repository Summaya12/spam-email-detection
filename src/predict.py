"""
=========================================================
Spam Email Detection System

Prediction Module

Author : Your Name
Project : Spam Email Detection using Machine Learning
=========================================================
"""

from pathlib import Path
import joblib

from src.config import MODEL_PATH, VECTORIZER_PATH
from src.preprocessing import TextPreprocessor


class SpamPredictor:
    """
    Spam Email Prediction Class
    """

    def __init__(self):

        self.preprocessor = TextPreprocessor()

        self.model = self.load_model()

        self.vectorizer = self.load_vectorizer()

    # ---------------------------------------------------------
    # Load Trained Model
    # ---------------------------------------------------------

    def load_model(self):

        if not Path(MODEL_PATH).exists():

            raise FileNotFoundError(
                f"\nModel not found!\n"
                f"Expected Location:\n{MODEL_PATH}\n"
                f"Please train the model first."
            )

        return joblib.load(MODEL_PATH)

    # ---------------------------------------------------------
    # Load TF-IDF Vectorizer
    # ---------------------------------------------------------

    def load_vectorizer(self):

        if not Path(VECTORIZER_PATH).exists():

            raise FileNotFoundError(
                f"\nVectorizer not found!\n"
                f"Expected Location:\n{VECTORIZER_PATH}\n"
                f"Please train the model first."
            )

        return joblib.load(VECTORIZER_PATH)

    # ---------------------------------------------------------
    # Clean Input Text
    # ---------------------------------------------------------

    def preprocess(self, message):

        return self.preprocessor.clean_text(message)

    # ---------------------------------------------------------
    # Convert Text to Features
    # ---------------------------------------------------------

    def vectorize(self, cleaned_text):

        return self.vectorizer.transform([cleaned_text])

    # ---------------------------------------------------------
    # Predict Class
    # ---------------------------------------------------------

    def predict(self, message):
        """
        Returns:
            prediction_label
            confidence
        """

        cleaned = self.preprocess(message)

        features = self.vectorize(cleaned)

        prediction = self.model.predict(features)[0]

        confidence = None

        if hasattr(self.model, "predict_proba"):

            confidence = self.model.predict_proba(features).max()

        if prediction == 1:

            label = "Spam"

        else:

            label = "Ham"

        return {
            "label": label,
            "prediction": int(prediction),
            "confidence": confidence,
            "clean_text": cleaned
        }

    # ---------------------------------------------------------
    # Pretty Output
    # ---------------------------------------------------------

    def print_prediction(self, message):

        result = self.predict(message)

        print("=" * 60)
        print("SPAM EMAIL DETECTION")
        print("=" * 60)

        print("Original Message:")
        print(message)

        print("\nCleaned Message:")
        print(result["clean_text"])

        print("\nPrediction:")
        print(result["label"])

        if result["confidence"] is not None:

            print(
                f"Confidence: {result['confidence']*100:.2f}%"
            )

        print("=" * 60)


# ---------------------------------------------------------
# Testing
# ---------------------------------------------------------

if __name__ == "__main__":

    predictor = SpamPredictor()

    sample_messages = [

        "Congratulations! You have won a FREE iPhone. Click here to claim your reward.",

        "Dear student, your AI assignment submission deadline is tomorrow.",

        "URGENT! Your bank account has been suspended. Verify your details immediately.",

        "Hi, let's meet at 3 PM to discuss the project."

    ]

    for message in sample_messages:

        predictor.print_prediction(message)

        print("\n")