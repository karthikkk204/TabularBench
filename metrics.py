import numpy as np
import pandas as pd
import time
import psutil
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, explained_variance_score,
    log_loss, balanced_accuracy_score, matthews_corrcoef,
    mean_absolute_percentage_error, confusion_matrix
)
from sklearn.model_selection import cross_val_score

def get_available_metrics(task_type):
    """
    Returns available evaluation metrics based on the task type.
    
    Parameters:
    -----------
    task_type : str
        Either 'classification' or 'regression'
        
    Returns:
    --------
    dict
        Dictionary of available metrics with name as key and function as value
    """
    if task_type == "classification":
        return {
            "Accuracy": accuracy_score,
            "Balanced Accuracy": balanced_accuracy_score,
            "Precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average='weighted', zero_division=0),
            "Recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average='weighted', zero_division=0),
            "F1 Score": lambda y_true, y_pred: f1_score(y_true, y_pred, average='weighted', zero_division=0),
            "ROC AUC": lambda y_true, y_pred_proba: roc_auc_ovr(y_true, y_pred_proba),
            "Log Loss": lambda y_true, y_pred_proba: log_loss(y_true, y_pred_proba, labels=np.unique(y_true)),
            "Matthews Correlation Coefficient": matthews_corrcoef
        }
    elif task_type == "regression":
        return {
            "Mean Squared Error": mean_squared_error,
            "Root Mean Squared Error": lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
            "Mean Absolute Error": mean_absolute_error,
            "Mean Absolute Percentage Error": mean_absolute_percentage_error,
            "R² Score": r2_score,
            "Explained Variance": explained_variance_score
        }
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

def roc_auc_ovr(y_true, y_pred_proba):
    """
    Compute ROC AUC for multiclass using OVR (One-vs-Rest)
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities
        
    Returns:
    --------
    float
        ROC AUC score
    """
    try:
        # For binary classification
        if len(np.unique(y_true)) == 2:
            # If array is one dimensional, take the second column (class 1 probability)
            if len(y_pred_proba.shape) == 1 or y_pred_proba.shape[1] == 1:
                return roc_auc_score(y_true, y_pred_proba)
            else:
                return roc_auc_score(y_true, y_pred_proba[:, 1])
        # For multiclass
        else:
            return roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
    except Exception:
        # Fallback if ROC AUC cannot be computed
        return np.nan

def evaluate_model(model, X_test, y_test, selected_metrics, task_type, cv=5):
    """
    Evaluates a model using selected metrics, including performance and resource usage metrics.
    
    Parameters:
    -----------
    model : object
        Trained model
    X_test : DataFrame
        Test features
    y_test : Series
        Test target
    selected_metrics : list
        List of selected metric names
    task_type : str
        Either 'classification' or 'regression'
    cv : int
        Number of cross-validation folds for computing metric statistics
        
    Returns:
    --------
    dict
        Dictionary of metric results including execution time, memory usage, and CPU usage
    """
    # Get predictions
    start_time = time.time()
    process = psutil.Process(os.getpid())
    start_memory = process.memory_info().rss / (1024 * 1024)  # MB
    
    # Initialize CPU tracking with interval=None to just reset measurement
    process.cpu_percent(interval=None)
    
    # Start more accurate CPU timing
    start_time_cpu = time.time()
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probability predictions for classification
    y_pred_proba = None
    if task_type == "classification" and hasattr(model, "predict_proba"):
        try:
            y_pred_proba = model.predict_proba(X_test)
        except Exception:
            pass
    
    # Capture resource metrics after prediction
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Measure CPU usage over prediction duration
    cpu_usage = process.cpu_percent(interval=None)
    
    # Get memory usage
    end_memory = process.memory_info().rss / (1024 * 1024)  # MB
    memory_usage = end_memory - start_memory
    
    # Get available metrics
    available_metrics = get_available_metrics(task_type)
    
    # Compute selected metrics
    results = {}
    
    # Add standard metrics
    for metric_name in selected_metrics:
        if metric_name in available_metrics:
            metric_func = available_metrics[metric_name]
            
            try:
                if metric_name == "ROC AUC" or metric_name == "Log Loss":
                    if y_pred_proba is not None:
                        results[metric_name] = metric_func(y_test, y_pred_proba)
                    else:
                        results[metric_name] = np.nan
                else:
                    results[metric_name] = metric_func(y_test, y_pred)
            except Exception as e:
                print(f"Error computing {metric_name}: {str(e)}")
                results[metric_name] = np.nan
    
    # Add resource usage metrics
    results["execution_time"] = execution_time
    results["memory_usage_mb"] = memory_usage
    results["cpu_usage"] = cpu_usage
    
    # Add cross-validation metrics for classification models
    if task_type == "classification" and cv > 1:
        try:
            # Accuracy CV
            cv_accuracy = cross_val_score(model, X_test, y_test, cv=cv, scoring='accuracy')
            results["accuracy_mean"] = cv_accuracy.mean()
            results["accuracy_std"] = cv_accuracy.std()
            
            # Precision CV
            cv_precision = cross_val_score(model, X_test, y_test, cv=cv, scoring='precision_weighted')
            results["precision_mean"] = cv_precision.mean()
            results["precision_std"] = cv_precision.std()
            
            # Recall CV
            cv_recall = cross_val_score(model, X_test, y_test, cv=cv, scoring='recall_weighted')
            results["recall_mean"] = cv_recall.mean()
            results["recall_std"] = cv_recall.std()
            
            # F1 CV
            cv_f1 = cross_val_score(model, X_test, y_test, cv=cv, scoring='f1_weighted')
            results["f1_mean"] = cv_f1.mean()
            results["f1_std"] = cv_f1.std()
            
            # ROC AUC CV (if binary classification)
            if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
                cv_roc_auc = cross_val_score(model, X_test, y_test, cv=cv, scoring='roc_auc')
                results["roc_auc_mean"] = cv_roc_auc.mean()
                results["roc_auc_std"] = cv_roc_auc.std()
        except Exception as e:
            print(f"Error computing CV metrics: {str(e)}")
    
    return results

def get_confusion_matrix(model, X_test, y_test):
    """
    Generates confusion matrix for a classification model.
    
    Parameters:
    -----------
    model : object
        Trained model
    X_test : DataFrame
        Test features
    y_test : Series
        Test target
        
    Returns:
    --------
    array
        Confusion matrix
    """
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)
