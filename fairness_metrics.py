import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

def calculate_fairness_metrics(y_true, y_pred, protected_attribute_values):
    """
    Calculate fairness metrics for a classification model.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    protected_attribute_values : array-like
        Values of the protected attribute (e.g., gender, race)
        
    Returns:
    --------
    dict
        Dictionary containing fairness metrics
    """
    # Get unique protected attribute values
    unique_values = np.unique(protected_attribute_values)
    
    if len(unique_values) < 2:
        raise ValueError("At least two unique values in protected attribute are required")
    
    results = {}
    
    # Calculate metrics for each protected group
    group_metrics = {}
    
    for value in unique_values:
        # Get indices for this group
        group_indices = (protected_attribute_values == value)
        
        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_true[group_indices], y_pred[group_indices], labels=[0, 1]
        ).ravel()
        
        # Calculate metrics
        acceptance_rate = (tp + fp) / (tp + fp + tn + fn)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive predictive value
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True positive rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False positive rate
        
        group_metrics[value] = {
            "acceptance_rate": acceptance_rate,
            "ppv": ppv,
            "tpr": tpr,
            "fpr": fpr
        }
    
    # Calculate demographic parity difference
    # Difference in acceptance rates between groups
    values_list = list(unique_values)
    demographic_parity_diff = abs(
        group_metrics[values_list[0]]["acceptance_rate"] - 
        group_metrics[values_list[1]]["acceptance_rate"]
    )
    
    # Calculate disparate impact
    # Ratio of acceptance rates between groups
    disparate_impact = (
        group_metrics[values_list[0]]["acceptance_rate"] / 
        group_metrics[values_list[1]]["acceptance_rate"]
        if group_metrics[values_list[1]]["acceptance_rate"] > 0 else float('inf')
    )
    
    # Calculate equal opportunity difference
    # Difference in true positive rates between groups
    equal_opportunity_diff = abs(
        group_metrics[values_list[0]]["tpr"] - 
        group_metrics[values_list[1]]["tpr"]
    )
    
    # Add metrics to results
    results["demographic_parity_difference"] = demographic_parity_diff
    results["disparate_impact"] = disparate_impact
    results["equal_opportunity_difference"] = equal_opportunity_diff
    
    return results

def evaluate_model_fairness(model, X_test, y_test, protected_attributes):
    """
    Evaluates a model's fairness using multiple metrics.
    
    Parameters:
    -----------
    model : object
        Trained model
    X_test : DataFrame
        Test features
    y_test : Series
        Test target
    protected_attributes : dict
        Dictionary where keys are column names and values are attribute names
        
    Returns:
    --------
    dict
        Dictionary of fairness metrics results
    """
    y_pred = model.predict(X_test)
    
    fairness_results = {}
    
    for column, attribute_name in protected_attributes.items():
        if column in X_test.columns:
            # Get protected attribute values
            protected_values = X_test[column].values
            
            # Calculate fairness metrics
            metrics = calculate_fairness_metrics(y_test, y_pred, protected_values)
            
            # Add metrics to results with attribute name
            for metric_name, value in metrics.items():
                fairness_results[f"{metric_name}_{attribute_name}"] = value
    
    return fairness_results

def pareto_frontier_metrics(model_results):
    """
    Calculate Pareto frontier for multiple objectives.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
        
    Returns:
    --------
    DataFrame
        DataFrame containing Pareto optimal points
    """
    # Create DataFrame from model results
    data = []
    for model_name, result in model_results.items():
        metrics = result["metrics"]
        # Get accuracy, inference time, and memory usage
        row = {
            "Model": model_name,
            "Accuracy": metrics.get("accuracy_mean", 0),
            "Inference Time": metrics.get("execution_time", 0),
            "Memory Usage": metrics.get("memory_usage_mb", 0)
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Identify Pareto optimal points
    # A point is Pareto optimal if no other point is better in all objectives
    pareto_optimal = []
    
    for i, row in df.iterrows():
        # For accuracy, higher is better; for inference time and memory, lower is better
        dominated = False
        
        for j, other_row in df.iterrows():
            if i != j:
                if (other_row["Accuracy"] >= row["Accuracy"] and 
                    other_row["Inference Time"] <= row["Inference Time"] and 
                    other_row["Memory Usage"] <= row["Memory Usage"] and
                    (other_row["Accuracy"] > row["Accuracy"] or 
                     other_row["Inference Time"] < row["Inference Time"] or 
                     other_row["Memory Usage"] < row["Memory Usage"])):
                    dominated = True
                    break
        
        if not dominated:
            pareto_optimal.append(row)
    
    return pd.DataFrame(pareto_optimal)