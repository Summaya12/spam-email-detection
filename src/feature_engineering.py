"""
=========================================================
Spam Email Detection System

Feature Engineering Module

Author : Your Name
=========================================================
"""

from pathlib import Path
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    MAX_FEATURES,
    NGRAM_RANGE,
    MIN_DF,
    MAX_DF,
    STOP_WORDS,
    VECTORIZER_PATH
)


class FeatureEngineer:
    """
    Create TF-IDF features for Machine Learning.
    """

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            max_features=MAX_FEATURES,
            ngram_range=NGRAM_RANGE,
            min_df=MIN_DF,
            max_df=MAX_DF,
            stop_words=STOP_WORDS
        )

    # ---------------------------------------------------
    # Fit & Transform
    # ---------------------------------------------------

    def fit_transform(self, texts):
        """
        Learn vocabulary and transform training text.
        """

        features = self.vectorizer.fit_transform(texts)

        return features

    # ---------------------------------------------------
    # Transform Only
    # ---------------------------------------------------

    def transform(self, texts):
        """
        Transform new text using saved vocabulary.
        """

        return self.vectorizer.transform(texts)

    # ---------------------------------------------------
    # Save Vectorizer
    # ---------------------------------------------------

    def save_vectorizer(self):

        Path(VECTORIZER_PATH).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.vectorizer,
            VECTORIZER_PATH
        )

        print("=" * 60)
        print("Vectorizer Saved Successfully")
        print(VECTORIZER_PATH)
        print("=" * 60)

    # ---------------------------------------------------
    # Load Vectorizer
    # ---------------------------------------------------

    @staticmethod
    def load_vectorizer():

        if not Path(VECTORIZER_PATH).exists():

            raise FileNotFoundError(
                "Vectorizer not found.\n"
                "Please train the model first."
            )

        return joblib.load(VECTORIZER_PATH)

    # ---------------------------------------------------
    # Get Feature Names
    # ---------------------------------------------------

    def get_feature_names(self):

        return self.vectorizer.get_feature_names_out()

    # ---------------------------------------------------
    # Feature Information
    # ---------------------------------------------------

    def feature_summary(self):

        print("=" * 60)

        print("TF-IDF Feature Summary")

        print("=" * 60)

        print(
            f"Maximum Features : {MAX_FEATURES}"
        )

        print(
            f"N-Gram Range     : {NGRAM_RANGE}"
        )

        print(
            f"Minimum DF       : {MIN_DF}"
        )

        print(
            f"Maximum DF       : {MAX_DF}"
        )

        print(
            f"Stop Words       : {STOP_WORDS}"
        )

        print("=" * 60)


# -------------------------------------------------------
# Test Module
# -------------------------------------------------------

if __name__ == "__main__":

    sample_messages = [

        "Congratulations you won a free lottery ticket",

        "Meeting has been scheduled tomorrow morning",

        "Claim your prize now by clicking this link",

        "Please review the attached project report",

        "Win cash rewards instantly"

    ]

    feature_engineer = FeatureEngineer()

    X = feature_engineer.fit_transform(
        sample_messages
    )

    feature_engineer.feature_summary()

    print()

    print("Feature Matrix Shape")

    print(X.shape)

    print()

    print("First 30 Features")

    print(
        feature_engineer.get_feature_names()[:30]
    )

    feature_engineer.save_vectorizer()