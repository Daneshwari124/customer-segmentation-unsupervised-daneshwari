import pandas as pd
import datetime as dt
import warnings

warnings.filterwarnings("ignore")

def create_rfm(df):
    # Convert date safely (no warning)
    df['InvoiceDate'] = pd.to_datetime(
        df['InvoiceDate'],
        infer_datetime_format=True,
        errors='coerce'
    )

    # Drop invalid dates
    df = df.dropna(subset=['InvoiceDate'])

    # Create TotalPrice if not exists
    if 'TotalPrice' not in df.columns:
        df['TotalPrice'] = df['Quantity'] * df['Price']

    # Fix column names (important for your dataset)
    df = df.rename(columns={
        'Customer ID': 'CustomerID',
        'Invoice': 'InvoiceNo'
    })

    # Remove missing CustomerID
    df = df.dropna(subset=['CustomerID'])

    # Snapshot date
    snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days=1)

    # Create RFM
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
        'InvoiceNo': 'count',
        'TotalPrice': 'sum'
    })

    # Rename columns
    rfm.columns = ['Recency', 'Frequency', 'Monetary']

    # Remove invalid values
    rfm = rfm[(rfm['Frequency'] > 0) & (rfm['Monetary'] > 0)]

    # Reset index
    rfm = rfm.reset_index(drop=True)

    print("RFM shape:", rfm.shape)

    return rfm