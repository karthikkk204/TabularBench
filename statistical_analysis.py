import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from scipy import stats
import itertools
import requests
import json
import time

def perform_cross_validation(models, X, y, cv=5, task_type="classification"):
    """
    Performs cross-validation for multiple models.
    
    Parameters:
    -----------
    models : dict
        Dictionary of models with name as key and model object as value
    X : DataFrame
        Features
    y : Series
        Target
    cv : int
        Number of cross-validation folds
    task_type : str
        Either 'classification' or 'regression'
        
    Returns:
    --------
    DataFrame
        DataFrame containing cross-validation results
    """
    # Choose scoring metric based on task type
    if task_type == "classification":
        scoring = "accuracy"
    else:
        scoring = "neg_mean_squared_error"
    
    # Perform cross-validation for each model
    cv_results = {}
    
    for model_name, model in models.items():
        try:
            # Perform cross-validation
            cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            
            # Store results
            cv_results[model_name] = cv_scores
        except Exception as e:
            print(f"Error performing cross-validation for {model_name}: {str(e)}")
    
    # Convert to DataFrame
    cv_df = pd.DataFrame(cv_results)
    
    # Calculate mean and std
    cv_df.loc["mean"] = cv_df.mean()
    cv_df.loc["std"] = cv_df.std()
    
    return cv_df

def perform_statistical_tests(cv_results, model_names, tests):
    """
    Performs statistical tests on cross-validation results.
    
    Parameters:
    -----------
    cv_results : DataFrame
        DataFrame containing cross-validation results
    model_names : list
        List of model names to compare
    tests : list
        List of tests to perform
        
    Returns:
    --------
    dict
        Dictionary containing test results
    """
    # Remove mean and std rows
    cv_data = cv_results.drop(["mean", "std"], errors="ignore")
    
    # Keep only selected models
    cv_data = cv_data[model_names]
    
    # Perform tests
    test_results = {}
    
    if "t-test" in tests:
        test_results["t-test"] = perform_paired_t_test(cv_data, model_names)
    
    if "Wilcoxon signed-rank test" in tests:
        test_results["Wilcoxon signed-rank test"] = perform_wilcoxon_test(cv_data, model_names)
    
    if "Friedman test" in tests:
        test_results["Friedman test"] = perform_friedman_test(cv_data, model_names)
    
    return test_results

def perform_paired_t_test(cv_data, model_names):
    """
    Performs paired t-tests between all pairs of models.
    
    Parameters:
    -----------
    cv_data : DataFrame
        DataFrame containing cross-validation results
    model_names : list
        List of model names to compare
        
    Returns:
    --------
    DataFrame
        DataFrame containing t-test results
    """
    # Create pairwise combinations of models
    model_pairs = list(itertools.combinations(model_names, 2))
    
    # Perform paired t-test for each pair
    results = []
    
    for model1, model2 in model_pairs:
        # Get CV scores
        scores1 = cv_data[model1]
        scores2 = cv_data[model2]
        
        # Perform t-test
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        
        # Store results
        results.append({
            "Model 1": model1,
            "Model 2": model2,
            "t-statistic": t_stat,
            "p-value": p_value,
            "Significant": p_value < 0.05
        })
    
    # Convert to DataFrame
    return pd.DataFrame(results)

def perform_wilcoxon_test(cv_data, model_names):
    """
    Performs Wilcoxon signed-rank tests between all pairs of models.
    
    Parameters:
    -----------
    cv_data : DataFrame
        DataFrame containing cross-validation results
    model_names : list
        List of model names to compare
        
    Returns:
    --------
    DataFrame
        DataFrame containing Wilcoxon test results
    """
    # Create pairwise combinations of models
    model_pairs = list(itertools.combinations(model_names, 2))
    
    # Perform Wilcoxon test for each pair
    results = []
    
    for model1, model2 in model_pairs:
        # Get CV scores
        scores1 = cv_data[model1]
        scores2 = cv_data[model2]
        
        # Perform Wilcoxon test
        w_stat, p_value = stats.wilcoxon(scores1, scores2)
        
        # Store results
        results.append({
            "Model 1": model1,
            "Model 2": model2,
            "W-statistic": w_stat,
            "p-value": p_value,
            "Significant": p_value < 0.05
        })
    
    # Convert to DataFrame
    return pd.DataFrame(results)

def perform_friedman_test(cv_data, model_names):
    """
    Performs Friedman test on all models.
    
    Parameters:
    -----------
    cv_data : DataFrame
        DataFrame containing cross-validation results
    model_names : list
        List of model names to compare
        
    Returns:
    --------
    DataFrame
        DataFrame containing Friedman test results
    """
    # Check if at least 3 models are provided
    if len(model_names) < 3:
        return pd.DataFrame({
            "Test": ["Friedman test"],
            "p-value": [np.nan],
            "Significant": [False],
            "Note": ["At least 3 models required for Friedman test"]
        })
    
    # Extract data
    data = cv_data[model_names].values
    
    # Perform Friedman test
    try:
        chi2, p_value = stats.friedmanchisquare(*[data[:, i] for i in range(data.shape[1])])
        
        # Store results
        results = pd.DataFrame({
            "Test": ["Friedman test"],
            "chi2": [chi2],
            "p-value": [p_value],
            "Significant": [p_value < 0.05],
            "Note": [""]
        })
        
        return results
    except Exception as e:
        return pd.DataFrame({
            "Test": ["Friedman test"],
            "p-value": [np.nan],
            "Significant": [False],
            "Note": [f"Error: {str(e)}"]
        })

def generate_fallback_insights(dataset_profile, model_results, metrics):
    """
    Generate fallback insights without using external API.
    
    Parameters:
    -----------
    dataset_profile : dict or None
        Dataset profile from model_recommender.analyze_dataset
    model_results : dict
        Dictionary of model results
    metrics : list
        List of metrics used for evaluation
        
    Returns:
    --------
    str
        Human-readable insights based on the data
    """
    insights = []
    
    # Check if we have model results
    if not model_results:
        return "No model results available to generate insights."
    
    # Find the best model based on accuracy or first available metric
    best_model = None
    best_score = -1
    
    for model_name, result in model_results.items():
        metric_name = "accuracy"
        if metric_name in result["metrics"] and result["metrics"][metric_name] > best_score:
            best_model = model_name
            best_score = result["metrics"][metric_name]
    
    if not best_model and metrics:
        # Try with the first available metric
        for model_name, result in model_results.items():
            for metric in metrics:
                if metric in result["metrics"] and result["metrics"][metric] > best_score:
                    best_model = model_name
                    best_score = result["metrics"][metric]
                    metric_name = metric
                    break
    
    if best_model:
        insights.append(f"<strong>Model Performance:</strong> {best_model} achieved the highest overall performance with a {metric_name} of {best_score:.4f}.")
    
    # Compare resource usage
    fastest_model = min(model_results.items(), key=lambda x: x[1].get("execution_time", float("inf")))[0]
    memory_efficient_model = min(model_results.items(), key=lambda x: x[1].get("memory_usage_mb", float("inf")))[0]
    
    insights.append(f"<strong>Resource Efficiency:</strong> {fastest_model} was the fastest model for predictions, while {memory_efficient_model} was the most memory-efficient.")
    
    # General recommendations
    insights.append("<strong>Recommendations:</strong>")
    
    if best_model:
        insights.append(f"• Consider {best_model} as your primary model based on performance metrics.")
    
    insights.append("• Evaluate the trade-off between performance and resource usage for your specific application needs.")
    insights.append("• For production deployment, consider ensemble methods that combine multiple models for improved robustness.")
    
    return "<br>".join(insights)

def generate_ai_insights(dataset_profile, model_results, metrics):
    """
    Generates AI-powered insights about model performance and dataset characteristics.
    
    Parameters:
    -----------
    dataset_profile : dict
        Dataset profile from model_recommender.analyze_dataset
    model_results : dict
        Dictionary of model results
    metrics : list
        List of metrics used for evaluation
        
    Returns:
    --------
    str
        AI-generated insights
    """
    try:
        API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"
        API_KEY = "AIzaSyBinB55w160EWkbjEAOAfXb570YNnANEf4"
        
        # Extract key information from results
        model_metrics = {}
        for model_name, result in model_results.items():
            model_metrics[model_name] = {
                metric: result["metrics"].get(metric, None) 
                for metric in metrics if metric in result["metrics"]
            }
            # Add resource metrics
            for resource in ["execution_time", "memory_usage_mb", "cpu_usage"]:
                if resource in result:
                    model_metrics[model_name][resource] = result.get(resource, None)
        
        # Sort models by accuracy
        sorted_models = sorted(
            model_metrics.keys(), 
            key=lambda m: model_metrics[m].get("accuracy", 0), 
            reverse=True
        )
        
        # Get top 3 models
        top_models = sorted_models[:3]
        
        # Construct prompt for Gemini model
        prompt = f"""
        As an AI assistant specializing in machine learning, analyze this tabular dataset and model performance results.
        
        ## Dataset Characteristics:
        ```
        {json.dumps(dataset_profile, indent=2)}
        ```
        
        ## Model Performance Results:
        ```
        {json.dumps({model: model_metrics[model] for model in top_models}, indent=2)}
        ```
        
        Please provide insights on:
        1. Why certain models performed better based on dataset characteristics
        2. Trade-offs between the top performing models
        3. Strengths and weaknesses of the best model
        4. Suggestions for potential improvements
        
        Be specific, practical, and concise. Focus on the interplay between dataset properties and model performance.
        Limit your response to 3-4 paragraphs.
        """
        
        # Prepare the request
        headers = {
            "Content-Type": "application/json"
        }
        
        data = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 1024
            }
        }
        
        # Make the API request
        response = requests.post(
            f"{API_URL}?key={API_KEY}",
            headers=headers,
            json=data
        )
        
        if response.status_code == 200:
            result = response.json()
            text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            if text:
                return text
            
        # Fallback if API fails
        return generate_fallback_insights(dataset_profile, model_results, metrics)
    
    except Exception as e:
        print(f"Error generating AI insights: {str(e)}")
        return generate_fallback_insights(dataset_profile, model_results, metrics)
        
# This function has been replaced by the more comprehensive one above

def match_results_with_recommendations(model_results, recommendations):
    """
    Matches model results with recommendations to provide a comprehensive analysis.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary of model results
    recommendations : list
        List of model recommendations from model_recommender
        
    Returns:
    --------
    dict
        Dictionary with enhanced recommendations that include actual performance
    """
    # Create a dictionary to map recommendation ranks to scores
    enhanced_recommendations = {}
    
    # Get actual performance metrics sorted by accuracy
    actual_models = []
    for model_name, result in model_results.items():
        if "metrics" in result and "accuracy" in result["metrics"]:
            actual_models.append({
                "name": model_name,
                "accuracy": result["metrics"]["accuracy"],
                "f1": result["metrics"].get("f1", 0),
                "execution_time": result.get("execution_time", 0),
                "memory_usage": result.get("memory_usage_mb", 0)
            })
    
    # Sort models by accuracy
    actual_models = sorted(actual_models, key=lambda x: x["accuracy"], reverse=True)
    
    # Assign ranks
    for i, model in enumerate(actual_models):
        rank = i + 1
        model["rank"] = rank
    
    # Process each recommendation
    for i, rec in enumerate(recommendations):
        model_name = rec["model"]
        rec_score = i + 1  # Recommendation rank
        
        # Standardize model name to match results
        std_name = model_name
        if "Random" in model_name:
            std_name = "RandomForest"
        elif "Gradient" in model_name:
            std_name = "GradientBoosting"
        
        # Find matching result
        actual_performance = None
        actual_rank = None
        
        for model in actual_models:
            if std_name in model["name"]:
                actual_performance = model["accuracy"]
                actual_rank = model["rank"]
                break
        
        # Create enhanced recommendation
        key = model_name.replace(" ", "_")
        enhanced_recommendations[key] = {
            "model": model_name,
            "recommendation_score": rec_score,
            "actual_rank": actual_rank,
            "predicted_performance": rec.get("score", 0),
            "actual_performance": actual_performance,
            "score_difference": abs(rec_score - (actual_rank or 0)) if actual_rank else None,
            "profile": rec.get("profile", {}),
            "reasons": rec.get("reasons", [])
        }
    
    return enhanced_recommendations
