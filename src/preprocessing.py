import pandas as pd
def clean_data(df):
    df = df.dropna()
    return df

def encode_categorical(df):
    df = pd.get_dummies(df, drop_first=True)
    return df