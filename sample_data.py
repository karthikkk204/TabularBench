import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_wine, load_breast_cancer
import os

def create_sample_datasets(save_dir="."):
    """
    Creates sample datasets for testing the TabularBench tool.
    
    Parameters:
    -----------
    save_dir : str
        Directory where sample datasets will be saved
        
    Returns:
    --------
    list
        List of file paths
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Iris dataset (Classification)
    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    iris_df['target'] = iris.target
    iris_df['target'] = iris_df['target'].map({i: name for i, name in enumerate(iris.target_names)})
    iris_path = os.path.join(save_dir, "iris_dataset.csv")
    iris_df.to_csv(iris_path, index=False)
    
    # 2. Diabetes dataset (Regression)
    diabetes = load_diabetes()
    diabetes_df = pd.DataFrame(data=diabetes.data, columns=diabetes.feature_names)
    diabetes_df['target'] = diabetes.target
    diabetes_path = os.path.join(save_dir, "diabetes_dataset.csv")
    diabetes_df.to_csv(diabetes_path, index=False)
    
    # 3. Wine dataset (Classification)
    wine = load_wine()
    wine_df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    wine_df['target'] = wine.target
    wine_path = os.path.join(save_dir, "wine_dataset.csv")
    wine_df.to_csv(wine_path, index=False)
    
    # 4. Breast Cancer dataset (Binary Classification)
    cancer = load_breast_cancer()
    cancer_df = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    cancer_df['target'] = cancer.target
    cancer_df['target'] = cancer_df['target'].map({0: 'malignant', 1: 'benign'})
    cancer_path = os.path.join(save_dir, "breast_cancer_dataset.csv")
    cancer_df.to_csv(cancer_path, index=False)
    
    return [iris_path, diabetes_path, wine_path, cancer_path]

if __name__ == "__main__":
    # Create the sample datasets
    print("Creating sample datasets...")
    sample_paths = create_sample_datasets("sample_data")
    print(f"Sample datasets created successfully! Saved at: {sample_paths}")