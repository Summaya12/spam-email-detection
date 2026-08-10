"""
===========================================================
              SPAM EMAIL DETECTION
===========================================================

File:
    data_loader.py

Purpose:
    Load and prepare the spam email dataset.

Supported formats:

    1. v1, v2
    2. label, message
    3. text, label
===========================================================
"""

import pandas as pd

from src.config import DATA_FILE


def load_dataset():
    """
    Load the spam email dataset.

    Returns:
        pandas.DataFrame
    """

    # -----------------------------------------------------
    # CHECK DATASET
    # -----------------------------------------------------

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"""
Dataset not found!

Please place your dataset here:

{DATA_FILE}

Expected filename:

spam.csv
"""
        )


    # -----------------------------------------------------
    # LOAD CSV
    # -----------------------------------------------------

    try:

        df = pd.read_csv(
            DATA_FILE,
            encoding="utf-8"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            DATA_FILE,
            encoding="latin-1"
        )


    # -----------------------------------------------------
    # FORMAT 1
    # v1 = label
    # v2 = message
    # -----------------------------------------------------

    if (
        "v1" in df.columns
        and
        "v2" in df.columns
    ):

        df = df[
            ["v1", "v2"]
        ]

        df.columns = [
            "label",
            "message"
        ]


    # -----------------------------------------------------
    # FORMAT 2
    # label = label
    # message = text
    # -----------------------------------------------------

    elif (
        "label" in df.columns
        and
        "message" in df.columns
    ):

        df = df[
            ["label", "message"]
        ]


    # -----------------------------------------------------
    # FORMAT 3
    # text = message
    # label = label
    # -----------------------------------------------------

    elif (
        "text" in df.columns
        and
        "label" in df.columns
    ):

        df = df[
            ["label", "text"]
        ]

        df.columns = [
            "label",
            "message"
        ]


    # -----------------------------------------------------
    # INVALID DATASET
    # -----------------------------------------------------

    else:

        raise ValueError(
            """
Invalid dataset format.

Your CSV must contain one of these formats:

1. v1,v2

OR

2. label,message

OR

3. text,label
"""
        )


    # -----------------------------------------------------
    # REMOVE EMPTY ROWS
    # -----------------------------------------------------

    df = df.dropna(
        subset=[
            "label",
            "message"
        ]
    )


    # -----------------------------------------------------
    # CONVERT TO STRING
    # -----------------------------------------------------

    df["label"] = (
        df["label"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df["message"] = (
        df["message"]
        .astype(str)
        .str.strip()
    )


    # -----------------------------------------------------
    # KEEP ONLY HAM AND SPAM
    # -----------------------------------------------------

    df = df[
        df["label"].isin(
            [
                "ham",
                "spam"
            ]
        )
    ]


    # -----------------------------------------------------
    # REMOVE DUPLICATES
    # -----------------------------------------------------

    df = df.drop_duplicates(
        subset=[
            "message"
        ]
    )


    # -----------------------------------------------------
    # RESET INDEX
    # -----------------------------------------------------

    df = df.reset_index(
        drop=True
    )


    # -----------------------------------------------------
    # CHECK DATASET
    # -----------------------------------------------------

    if df.empty:

        raise ValueError(
            "Dataset is empty after preprocessing."
        )


    print(
        f"\nDataset successfully loaded: "
        f"{len(df)} records"
    )

    print(
        f"Columns: {list(df.columns)}"
    )


    return df