import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

def detect_data_types(df):
    """
    Automatically detects categorical and numerical columns in a DataFrame.
    
    Parameters:
    -----------
    df : DataFrame
        Pandas DataFrame
        
    Returns:
    --------
    tuple
        (categorical_columns, numerical_columns)
    """
    categorical_cols = []
    numerical_cols = []
    
    for col in df.columns:
        # Skip columns with too many unique values (>100) or high cardinality ratio
        unique_count = df[col].nunique()
        cardinality_ratio = unique_count / len(df)
        
        # Check if column is numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            if unique_count <= 10 or cardinality_ratio < 0.05:
                categorical_cols.append(col)
            else:
                numerical_cols.append(col)
        else:
            categorical_cols.append(col)
    
    return categorical_cols, numerical_cols

def preprocess_data(df, categorical_cols, numerical_cols, options):
    """
    Preprocesses data for modeling.
    
    Parameters:
    -----------
    df : DataFrame
        Pandas DataFrame
    categorical_cols : list
        List of categorical column names
    numerical_cols : list
        List of numerical column names
    options : dict
        Dictionary of preprocessing options
        
    Returns:
    --------
    DataFrame
        Preprocessed DataFrame
    """
    # Create a copy of the dataframe
    processed_df = df.copy()
    
    # Handle missing values
    if options.get("handle_missing", True):
        # Handle missing values in numerical columns
        if numerical_cols:
            num_imputer = SimpleImputer(strategy="mean")
            processed_df[numerical_cols] = num_imputer.fit_transform(processed_df[numerical_cols])
        
        # Handle missing values in categorical columns
        if categorical_cols:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            processed_df[categorical_cols] = cat_imputer.fit_transform(processed_df[categorical_cols])
    
    # Remove outliers using IQR method
    if options.get("remove_outliers", False) and numerical_cols:
        for col in numerical_cols:
            processed_df = remove_outliers_iqr(processed_df, col)
    
    # Encode categorical features
    encode_method = options.get("encode_method", "One-Hot Encoding")
    
    if categorical_cols:
        if encode_method == "One-Hot Encoding":
            processed_df = encode_categorical_features(processed_df, categorical_cols, method="one-hot")
        elif encode_method == "Label Encoding":
            processed_df = encode_categorical_features(processed_df, categorical_cols, method="label")
    
    # Scale numerical features
    scaling_method = options.get("feature_scaling", "StandardScaler")
    
    if scaling_method != "None" and numerical_cols:
        if scaling_method == "StandardScaler":
            scaler = StandardScaler()
        elif scaling_method == "MinMaxScaler":
            scaler = MinMaxScaler()
        
        processed_df[numerical_cols] = scaler.fit_transform(processed_df[numerical_cols])
    
    return processed_df

def remove_outliers_iqr(df, column, multiplier=1.5):
    """
    Removes outliers from a column using the IQR method.
    
    Parameters:
    -----------
    df : DataFrame
        Pandas DataFrame
    column : str
        Column name
    multiplier : float
        IQR multiplier (default: 1.5)
        
    Returns:
    --------
    DataFrame
        DataFrame with outliers removed
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

def encode_categorical_features(df, categorical_cols, method="one-hot"):
    """
    Encodes categorical features using the specified method.
    
    Parameters:
    -----------
    df : DataFrame
        Pandas DataFrame
    categorical_cols : list
        List of categorical column names
    method : str
        Encoding method, either "one-hot" or "label"
        
    Returns:
    --------
    DataFrame
        DataFrame with encoded categorical features
    """
    processed_df = df.copy()
    
    if method == "one-hot":
        # One-hot encode categorical columns
        for col in categorical_cols:
            # Skip if column has too many unique values
            if processed_df[col].nunique() > 10:
                # Use label encoding instead
                le = LabelEncoder()
                processed_df[col] = le.fit_transform(processed_df[col].astype(str))
            else:
                # Use one-hot encoding
                dummies = pd.get_dummies(processed_df[col], prefix=col, drop_first=False)
                processed_df = pd.concat([processed_df, dummies], axis=1)
                processed_df.drop(col, axis=1, inplace=True)
    
    elif method == "label":
        # Label encode categorical columns
        for col in categorical_cols:
            le = LabelEncoder()
            processed_df[col] = le.fit_transform(processed_df[col].astype(str))
    
    return processed_df
