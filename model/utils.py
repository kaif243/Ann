import pandas as pd

def load_data():

    df = pd.read_csv(
        "data/data.csv"
    )

    df.drop(
        columns=["id"],
        inplace=True,
        errors="ignore"
    )

    if "Unnamed: 32" in df.columns:

        df.drop(
            columns=["Unnamed: 32"],
            inplace=True
        )

    df["diagnosis"] = df["diagnosis"].map({
        "M": 0,
        "B": 1
    })

    return df