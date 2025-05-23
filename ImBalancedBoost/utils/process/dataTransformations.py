from sklearn.preprocessing import (
    RobustScaler,
    MinMaxScaler,
    StandardScaler
)
import pandas as pd
from sklearn.model_selection import train_test_split

def dataSplit(
    df: pd.DataFrame, 
    target: str,
    test_size: float = 0.2, 
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits the input DataFrame into training and testing sets using stratified sampling based on the target column.
    Returns separate feature sets and target sets for both training and testing.

    Parameters:
    -----------
    df : pd.DataFrame
        The input DataFrame containing both features and the target column.
    
    target : str
        The name of the target column used for stratification and as the prediction target.
    
    test_size : float, optional (default=0.2)
        Proportion of the dataset to include in the test split.
    
    random_state : int, optional (default=42)
        Random seed to ensure reproducibility of the split.

    Returns:
    --------
    tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        A tuple containing:
        - X_train: Training features
        - X_test: Testing features
        - y_train: Training target values
        - y_test: Testing target values
    """
    X = df.drop(columns=[target])
    y = df[target] 
    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )


def dataScaler(df: pd.DataFrame, categoricalColumns: list, scalerType: str) -> pd.DataFrame:
    """
    Applies a specified scaling method to all numerical columns in a DataFrame, 
    excluding the categorical columns.

    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame containing the dataset.
    
    categoricalColumns : list
        List of column names that are categorical and should not be scaled.
    
    scalerType : str
        Type of scaler to apply. Options:
            - "RobustScaler"
            - "MinMaxScaler"
            - "StandardScaler"
        If an invalid option is passed, StandardScaler is used by default.

    Returns:
    --------
    pd.DataFrame
        A new DataFrame with selected columns scaled.
    """

    # Identify which columns to scale
    columns_to_scale = df.columns.difference(categoricalColumns)

    # Scaler dictionary to choose from
    scalers = {
        "RobustScaler"  : RobustScaler(),
        "MinMaxScaler"  : MinMaxScaler(),
        "StandardScaler": StandardScaler()
    }

    # Select the requested scaler (default to StandardScaler if unknown)
    scaler = scalers.get(scalerType, StandardScaler())

    # Apply the scaler to the appropriate columns
    df2 = df.copy()
    df2[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])

    return df2


