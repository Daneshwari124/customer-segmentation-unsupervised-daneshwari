import pandas as pd

def preprocess(path):
    df = pd.read_csv(path, encoding='ISO-8859-1')

    # Remove negative values
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]

    return df