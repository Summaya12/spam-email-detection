"""
===========================================================
              SPAM EMAIL DETECTION
===========================================================

File:
    preprocessing.py

Purpose:
    Clean email text and create TF-IDF features.

NLP:
    TF-IDF

===========================================================
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer


# =========================================================
# CLEAN SINGLE TEXT
# =========================================================

def clean_text(text):
    """
    Clean one email message.
    """

    # Convert input to string
    text = str(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Remove email addresses
    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    # Remove special characters
    # Keep letters, numbers and spaces
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    # Remove leading/trailing spaces
    text = text.strip()

    return text


# =========================================================
# CLEAN MULTIPLE MESSAGES
# =========================================================

def clean_messages(messages):
    """
    Clean a Pandas Series containing
    multiple email messages.
    """

    return messages.apply(
        clean_text
    )


# =========================================================
# CREATE TF-IDF VECTORIZER
# =========================================================

def create_vectorizer():
    """
    Create and return a TF-IDF vectorizer.
    """

    vectorizer = TfidfVectorizer(

        # Convert text to lowercase
        lowercase=True,

        # Remove common English words
        stop_words="english",

        # Use single words + two-word combinations
        ngram_range=(1, 2),

        # Minimum document frequency
        min_df=1,

        # Ignore terms appearing in more than 95%
        # of documents
        max_df=0.95,

        # Apply sublinear TF scaling
        sublinear_tf=True,

        # Maximum number of features
        max_features=10000
    )

    return vectorizer