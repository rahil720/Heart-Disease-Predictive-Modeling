import pandas as pd

def preprocess_data(df):
    """
    Perform basic preprocessing on the dataset.

    Steps:
    1. Remove duplicate rows.
    2. Handle missing values.
    """

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Fill missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    return df