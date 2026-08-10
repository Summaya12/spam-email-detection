"""
===========================================================
              SPAM EMAIL DETECTION
===========================================================

File:
    train.py

Purpose:
    Train and evaluate the Spam Email Detection model.

Algorithm:
    Multinomial Naive Bayes

Feature Extraction:
    TF-IDF

===========================================================
"""

import joblib

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.config import (
    MODEL_FILE,
    CONFUSION_MATRIX_FILE,
    CLASS_DISTRIBUTION_FILE,
    create_directories
)

from src.data_loader import load_dataset

from src.preprocessing import (
    clean_messages,
    create_vectorizer
)

from src.utils import (
    save_confusion_matrix,
    save_class_distribution
)


def train_model():

    print("\n" + "=" * 65)

    print("              SPAM EMAIL DETECTION")

    print("=" * 65)


    # =====================================================
    # CREATE PROJECT DIRECTORIES
    # =====================================================

    print("\n[1] Creating project directories...")

    create_directories()

    print("Directories ready.")


    # =====================================================
    # LOAD DATASET
    # =====================================================

    print("\n[2] Loading dataset...")

    df = load_dataset()

    print(
        f"Dataset loaded successfully: {df.shape}"
    )


    # =====================================================
    # SHOW DATASET INFORMATION
    # =====================================================

    print("\n[3] Dataset information:")

    print(
        df.head()
    )

    print("\nClass distribution:")

    print(
        df["label"].value_counts()
    )


    # =====================================================
    # CLEAN TEXT
    # =====================================================

    print("\n[4] Cleaning email messages...")

    df["message"] = clean_messages(
        df["message"]
    )

    print(
        "Text preprocessing completed."
    )


    # =====================================================
    # SAVE CLASS DISTRIBUTION GRAPH
    # =====================================================

    print(
        "\n[5] Creating class distribution graph..."
    )

    save_class_distribution(
        df["label"],
        CLASS_DISTRIBUTION_FILE
    )

    print(
        f"Graph saved at:\n{CLASS_DISTRIBUTION_FILE}"
    )


    # =====================================================
    # FEATURES AND TARGET
    # =====================================================

    X = df["message"]

    y = df["label"]


    # =====================================================
    # TRAIN TEST SPLIT
    # =====================================================

    print("\n[6] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y
    )

    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )


    # =====================================================
    # CREATE MACHINE LEARNING PIPELINE
    # =====================================================

    print(
        "\n[7] Creating TF-IDF + Naive Bayes pipeline..."
    )

    model = Pipeline(
        [
            (
                "tfidf",

                create_vectorizer()
            ),

            (
                "classifier",

                MultinomialNB(
                    alpha=0.1
                )
            )
        ]
    )


    # =====================================================
    # TRAIN MODEL
    # =====================================================

    print("\n[8] Training Machine Learning model...")

    model.fit(
        X_train,
        y_train
    )

    print(
        "Model training completed successfully."
    )


    # =====================================================
    # MAKE PREDICTIONS
    # =====================================================

    print("\n[9] Making predictions...")

    y_pred = model.predict(
        X_test
    )


    # =====================================================
    # MODEL EVALUATION
    # =====================================================

    print("\n[10] Evaluating model...")

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )


    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    print("\n" + "=" * 65)

    print("                    MODEL RESULTS")

    print("=" * 65)

    print(
        f"\nAccuracy : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision: {precision * 100:.2f}%"
    )

    print(
        f"Recall   : {recall * 100:.2f}%"
    )

    print(
        f"F1 Score : {f1 * 100:.2f}%"
    )


    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    print(
        "\n[11] Creating confusion matrix..."
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[
            "ham",
            "spam"
        ]
    )

    save_confusion_matrix(
        matrix,
        CONFUSION_MATRIX_FILE
    )

    print(
        f"Confusion matrix saved at:\n"
        f"{CONFUSION_MATRIX_FILE}"
    )


    # =====================================================
    # SAVE TRAINED MODEL
    # =====================================================

    print(
        "\n[12] Saving trained model..."
    )

    joblib.dump(
        model,
        MODEL_FILE
    )

    print(
        f"Model saved successfully at:\n"
        f"{MODEL_FILE}"
    )


    # =====================================================
    # FINAL MESSAGE
    # =====================================================

    print("\n" + "=" * 65)

    print(
        "             TRAINING COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print("\nYou can now run the web application:")

    print(
        "\npython app.py"
    )

    print(
        "\nThen open:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print("\n")

    return model


# =========================================================
# RUN TRAINING
# =========================================================

if __name__ == "__main__":

    train_model()