import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load transaction data from CSV.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        DataFrame: Loaded transaction data.
    """
    return pd.read_csv(file_path)


def preprocess_data(df: pd.DataFrame):
    """
    Preprocess the transaction dataset:
    - Select numerical features
    - Scale data for clustering

    Args:
        df (DataFrame): Raw transaction dataframe

    Returns:
        df (DataFrame): Original dataframe
        X (DataFrame): Selected numerical features
        X_scaled (ndarray): Scaled feature matrix
        scaler (StandardScaler): Fitted scaler object
    """
    # Select numerical features
    X = df[["Amount", "Time(min)"]]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df, X, X_scaled, scaler
