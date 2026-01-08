import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
import xgboost as xgb

# Set flags for libraries that require additional system dependencies
LIGHTGBM_AVAILABLE = False
CATBOOST_AVAILABLE = False

def get_available_models(task_type):
    """
    Returns available models based on the task type.
    
    Parameters:
    -----------
    task_type : str
        Either 'classification' or 'regression'
        
    Returns:
    --------
    dict
        Dictionary of available models with name as key and model class as value
    """
    if task_type == "classification":
        models = {
            "Random Forest": RandomForestClassifier,
            "XGBoost": xgb.XGBClassifier,
            "Gradient Boosting": GradientBoostingClassifier,
            "Logistic Regression": LogisticRegression,
            "SVM": SVC
        }
        
        # Add LightGBM if available
        if LIGHTGBM_AVAILABLE:
            models["LightGBM"] = lgb.LGBMClassifier
            
        # Add CatBoost if available
        if CATBOOST_AVAILABLE:
            models["CatBoost"] = CatBoostClassifier
            
        return models
    
    elif task_type == "regression":
        models = {
            "Random Forest": RandomForestRegressor,
            "XGBoost": xgb.XGBRegressor,
            "Gradient Boosting": GradientBoostingRegressor,
            "Linear Regression": LinearRegression,
            "Ridge Regression": Ridge,
            "Lasso Regression": Lasso,
            "SVM": SVR
        }
        
        # Add LightGBM if available
        if LIGHTGBM_AVAILABLE:
            models["LightGBM"] = lgb.LGBMRegressor
            
        # Add CatBoost if available
        if CATBOOST_AVAILABLE:
            models["CatBoost"] = CatBoostRegressor
            
        return models
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

def get_default_params(model_name, task_type):
    """
    Returns default parameters for a specific model.
    
    Parameters:
    -----------
    model_name : str
        Name of the model
    task_type : str
        Either 'classification' or 'regression'
        
    Returns:
    --------
    dict
        Dictionary of default parameters
    """
    if model_name == "Random Forest":
        return {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42
        }
    elif model_name == "XGBoost":
        if task_type == "classification":
            return {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "binary:logistic",
                "random_state": 42
            }
        else:
            return {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "reg:squarederror",
                "random_state": 42
            }
    elif model_name == "LightGBM":
        if task_type == "classification":
            return {
                "n_estimators": 100,
                "num_leaves": 31,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42
            }
        else:
            return {
                "n_estimators": 100,
                "num_leaves": 31,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42
            }
    elif model_name == "CatBoost":
        return {
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.1,
            "random_seed": 42,
            "verbose": 0
        }
    elif model_name == "Gradient Boosting":
        return {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.1,
            "random_state": 42
        }
    elif model_name == "Logistic Regression":
        return {
            "C": 1.0,
            "max_iter": 1000,
            "random_state": 42
        }
    elif model_name == "Linear Regression":
        return {}
    elif model_name == "Ridge Regression":
        return {
            "alpha": 1.0,
            "random_state": 42
        }
    elif model_name == "Lasso Regression":
        return {
            "alpha": 1.0,
            "random_state": 42
        }
    elif model_name == "SVM":
        if task_type == "classification":
            return {
                "C": 1.0,
                "kernel": "rbf",
                "gamma": "scale",
                "probability": True,
                "random_state": 42
            }
        else:
            return {
                "C": 1.0,
                "kernel": "rbf",
                "gamma": "scale"
                # SVR doesn't accept random_state
            }
    else:
        return {}

def train_model(model_name, model_params, X_train, y_train, task_type):
    """
    Trains a model with specified parameters.
    
    Parameters:
    -----------
    model_name : str
        Name of the model to train
    model_params : dict
        Dictionary of model parameters
    X_train : DataFrame
        Training features
    y_train : Series
        Training target
    task_type : str
        Either 'classification' or 'regression'
        
    Returns:
    --------
    object
        Trained model
    """
    # Get model class
    model_class = get_available_models(task_type)[model_name]
    
    # Create model instance with parameters
    model = model_class(**model_params)
    
    # Train model
    model.fit(X_train, y_train)
    
    return model
