"""
===========================================================
              SPAM EMAIL DETECTION SYSTEM
===========================================================

File:
    main.py

Purpose:
    Main entry point for training the Spam Email Detection
    Machine Learning model.

Workflow:
    Dataset
       ↓
    Text Cleaning
       ↓
    TF-IDF Vectorization
       ↓
    Train/Test Split
       ↓
    Multinomial Naive Bayes
       ↓
    Model Evaluation
       ↓
    Save Model
       ↓
    Generate Graphs

Author:
    Your Name
===========================================================
"""

from src.train import train_model


def main():
    """
    Start the model training process.
    """

    print("\n")
    print("=" * 65)
    print("        SPAM EMAIL DETECTION SYSTEM")
    print("=" * 65)
    print("\nStarting model training...\n")

    try:
        # Train the Machine Learning model
        train_model()

        print("\n")
        print("=" * 65)
        print("        MODEL TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 65)
        print("\nYou can now start the Flask web application.")
        print("\nRun:")
        print("    python app.py")
        print("\nThen open:")
        print("    http://127.0.0.1:5000")
        print("\n")

    except FileNotFoundError as error:

        print("\n" + "=" * 65)
        print("                 FILE ERROR")
        print("=" * 65)
        print(f"\n{error}")
        print("\nPlease check your dataset location.")
        print("Expected location:")
        print("    data/spam.csv")
        print("\n")

    except Exception as error:

        print("\n" + "=" * 65)
        print("                 ERROR")
        print("=" * 65)
        print(f"\n{error}")
        print("\nPlease check the error message above.")
        print("\n")


if __name__ == "__main__":
    main()