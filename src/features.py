import pandas as pd

def prepare_features(df):

    # Target
    y = df['is_wicket']

    # ✅ Keep ONLY numeric columns
    X = df.select_dtypes(include=['int64', 'float64'])

    # ✅ Remove target from features if present
    if 'is_wicket' in X.columns:
        X = X.drop(columns=['is_wicket'])

    # ✅ Handle missing values
    X = X.fillna(0)

    return X, y