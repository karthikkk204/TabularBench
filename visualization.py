import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns

def plot_metric_comparison_bars(cv_results, model_names, metric):
    """
    Creates a bar chart comparing models on a specific cross-validation metric.
    
    Parameters:
    -----------
    cv_results : DataFrame
        DataFrame containing cross-validation results
    model_names : list
        List of model names to include in the comparison
    metric : str
        Name of the metric to compare
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Create bar chart
    fig = go.Figure()
    for model in model_names:
        if model in cv_results.index and metric in cv_results.columns:
            fig.add_trace(go.Bar(
                name=model,
                x=[model],
                y=[cv_results.loc[model, metric]],
                error_y=dict(
                    type='data',
                    array=[cv_results.loc[model, metric.replace("mean", "std")]],
                    visible=True
                )
            ))
    
    fig.update_layout(
        title=f"{metric} Comparison (with standard deviation)",
        xaxis_title="Model",
        yaxis_title=metric,
        barmode='group',
        height=500
    )
    
    return fig

def plot_resource_performance(model_results, resource_metric, performance_metric):
    """
    Creates a scatter plot comparing a resource metric with a performance metric.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    resource_metric : str
        Name of the resource metric (e.g., 'execution_time', 'memory_usage_mb')
    performance_metric : str
        Name of the performance metric (e.g., 'Accuracy', 'F1 Score')
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Extract metric values for each model
    models = []
    resource_values = []
    performance_values = []
    
    for model_name, result in model_results.items():
        if resource_metric in result and performance_metric in result["metrics"]:
            models.append(model_name)
            resource_values.append(result[resource_metric])
            performance_values.append(result["metrics"][performance_metric])
    
    # Create dataframe for plotting
    df = pd.DataFrame({
        "Model": models,
        resource_metric: resource_values,
        performance_metric: performance_values
    })
    
    # Create scatter plot
    fig = px.scatter(
        df, 
        x=resource_metric, 
        y=performance_metric,
        color="Model",
        text="Model",
        size=[30] * len(models),
        hover_data=["Model", resource_metric, performance_metric]
    )
    
    fig.update_traces(
        textposition='top center',
        marker=dict(line=dict(width=1, color='DarkSlateGrey'))
    )
    
    fig.update_layout(
        title=f"{performance_metric} vs. {resource_metric}",
        xaxis_title=resource_metric,
        yaxis_title=performance_metric,
        height=600,
        hovermode="closest"
    )
    
    return fig

def plot_model_comparison(model_results, metric_name):
    """
    Creates a modern bar chart comparing models on a specific metric.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    metric_name : str
        Name of the metric to compare
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Extract metric values for each model
    models = []
    values = []
    
    for model_name, result in model_results.items():
        if metric_name in result["metrics"]:
            models.append(model_name)
            values.append(result["metrics"][metric_name])
    
    # Create dataframe for plotting
    df = pd.DataFrame({
        "Model": models,
        metric_name: values
    })
    
    # Sort by metric value
    df = df.sort_values(by=metric_name, ascending=False)
    
    # Determine if higher or lower values are better
    is_lower_better = metric_name.startswith(("Mean", "Log"))
    
    # Use a modern color palette
    color_list = ['#1E88E5', '#5E35B1', '#43A047', '#FB8C00', '#E53935', '#8E24AA', '#00ACC1', '#3949AB', '#7CB342']
    if len(models) > len(color_list):
        # If more models than colors, repeat colors
        color_list = color_list * (len(models) // len(color_list) + 1)
    
    # Create bar chart with modern styling
    fig = go.Figure()
    
    # Add bars with gradient effect
    for i, (model, value) in enumerate(zip(df["Model"], df[metric_name])):
        fig.add_trace(go.Bar(
            x=[model],
            y=[value],
            name=model,
            marker_color=color_list[i],
            text=[f"{value:.4f}"],
            textposition="outside",
            width=0.7,  # Slightly thinner bars for modern look
            hoverinfo="text",
            hovertext=f"{model}: {value:.4f}",
            marker=dict(
                line=dict(width=0)  # No bar border
            )
        ))
    
    # Add a subtle grid for better readability
    fig.update_layout(
        title={
            'text': f"<b>Model Comparison - {metric_name}</b>",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': dict(size=22, color='#424242')
        },
        xaxis=dict(
            title="Model",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242'),
            showgrid=False,
        ),
        yaxis=dict(
            title=metric_name,
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242'),
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(220,220,220,0.5)'
        ),
        plot_bgcolor='rgba(0,0,0,0)',  # Transparent background
        paper_bgcolor='rgba(0,0,0,0)',  # Transparent paper
        margin=dict(l=40, r=40, t=80, b=80),
        height=550,
        showlegend=False,
        hovermode="closest"
    )
    
    return fig

def plot_feature_importance(model, model_name, feature_names, top_n=10):
    """
    Creates a horizontal bar chart of feature importances.
    
    Parameters:
    -----------
    model : object
        Trained model
    model_name : str
        Name of the model
    feature_names : array-like
        Names of the features
    top_n : int, optional
        Number of top features to display (default: 10)
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Extract feature importances
    if hasattr(model, "feature_importances_"):
        # Tree-based models
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # Linear models
        if len(model.coef_.shape) > 1:
            # For multiclass, take the mean of absolute values
            importances = np.mean(np.abs(model.coef_), axis=0)
        else:
            importances = np.abs(model.coef_)
    elif model_name in ["XGBoost", "LightGBM", "CatBoost"]:
        # Try to use built-in feature importance methods
        try:
            if model_name == "XGBoost":
                importances = model.get_booster().get_score(importance_type='gain')
                feature_names = list(importances.keys())
                importances = list(importances.values())
            elif model_name == "LightGBM":
                importances = model.booster_.feature_importance(importance_type='gain')
            elif model_name == "CatBoost":
                importances = model.get_feature_importance()
        except Exception:
            raise ValueError(f"Could not extract feature importances for {model_name}")
    else:
        raise ValueError(f"Model {model_name} does not provide feature importances")
    
    # Create dataframe for plotting
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })
    
    # Sort by importance in descending order
    df = df.sort_values(by="Importance", ascending=False)
    
    # Take top N features based on parameter
    df = df.head(top_n)
    
    # Reverse the order for better visualization (most important at top)
    df = df.iloc[::-1]
    
    # Create horizontal bar chart with modern styling
    fig = px.bar(
        df,
        y="Feature",
        x="Importance",
        orientation="h",
        color="Importance",
        color_continuous_scale=px.colors.sequential.Blues,
        text="Importance"
    )
    
    # Update layout with modern styling
    fig.update_layout(
        title=dict(
            text=f"<b>Feature Importance - {model_name}</b>",
            font=dict(size=20, color='#424242'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title="Importance",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242'),
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(220,220,220,0.5)'
        ),
        yaxis=dict(
            title="Feature",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242')
        ),
        coloraxis_showscale=False,
        height=min(400, 50 + top_n * 30),  # Adjust height based on number of features
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=80, b=20)
    )
    
    # Format text to show rounded values
    fig.update_traces(
        texttemplate='%{x:.4f}',
        textposition='outside'
    )
    
    return fig

def plot_confusion_matrices(model, X_test, y_test):
    """
    Creates confusion matrix visualizations.
    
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
    matplotlib.figure.Figure
        Matplotlib figure object
    """
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', values_format='d', ax=ax)
    
    # Set title
    ax.set_title('Confusion Matrix')
    
    return fig

def plot_residuals(model, X_test, y_test):
    """
    Creates residual plots for regression models.
    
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
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Calculate residuals
    residuals = y_test - y_pred
    
    # Create dataframe for plotting
    df = pd.DataFrame({
        "Predicted": y_pred,
        "Residuals": residuals,
        "Actual": y_test
    })
    
    # Create scatter plot with modern styling
    fig = px.scatter(
        df,
        x="Predicted",
        y="Residuals",
        color="Actual",
        color_continuous_scale=px.colors.sequential.Blues,
        labels={"Predicted": "Predicted Values", "Residuals": "Residuals"},
        opacity=0.75,
        template="plotly_white"
    )
    
    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="#E53935", line_width=2)
    
    # Update layout with modern styling
    fig.update_layout(
        title=dict(
            text="<b>Residual Analysis</b>",
            font=dict(size=20, color='#424242'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title="Predicted Values",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242'),
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(220,220,220,0.5)'
        ),
        yaxis=dict(
            title="Residuals",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242'),
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(220,220,220,0.5)'
        ),
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        coloraxis_colorbar=dict(
            title="Actual Value",
            title_font=dict(size=14, color='#424242'),
            tickfont=dict(size=12, color='#424242')
        )
    )
    
    return fig

def plot_metric_comparison_bars(model_results, metrics):
    """
    Creates a grid of bar charts for comparing models across multiple metrics.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    metrics : list
        List of metrics to compare
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Get list of models
    model_names = list(model_results.keys())
    
    # Prepare data for plotting
    df_metrics = []
    
    for model_name, result in model_results.items():
        model_metrics = {"Model": model_name}
        for metric in metrics:
            if metric in result["metrics"]:
                # Convert all metrics to strings to avoid type errors
                model_metrics[metric] = result["metrics"][metric]
        df_metrics.append(model_metrics)
    
    # Create dataframe
    df = pd.DataFrame(df_metrics)
    
    # If metrics is empty or no data available, return empty figure
    if len(metrics) == 0 or len(df) == 0:
        fig = go.Figure()
        fig.update_layout(title="No metrics available for comparison")
        return fig
    
    # Calculate the grid layout
    n_metrics = len(metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    # Create subplots
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=metrics)
    
    # Add bars for each metric
    metric_index = 0
    for row in range(1, n_rows + 1):
        for col in range(1, n_cols + 1):
            if metric_index < n_metrics:
                metric = metrics[metric_index]
                
                # Ensure the metric exists in the dataframe
                if metric in df.columns:
                    # Sort models by this metric
                    if df[metric].dtype in [np.float64, np.int64, float, int]:
                        df_sorted = df.sort_values(by=metric, ascending=False)
                        
                        # Determine if higher or lower values are better
                        is_lower_better = metric.startswith(("Mean", "Log"))
                        colorscale = "Blues_r" if is_lower_better else "Blues"
                        
                        # Create bar chart
                        fig.add_trace(
                            go.Bar(
                                x=df_sorted["Model"],
                                y=df_sorted[metric],
                                text=df_sorted[metric].round(4),
                                textposition="outside",
                                marker=dict(
                                    color=df_sorted[metric],
                                    colorscale=colorscale
                                ),
                                showlegend=False
                            ),
                            row=row, col=col
                        )
                        
                        # Add axis titles
                        fig.update_xaxes(title_text="", tickangle=45, row=row, col=col)
                        fig.update_yaxes(title_text=metric, row=row, col=col)
                
                metric_index += 1
    
    # Update layout with modern styling
    fig.update_layout(
        height=300 * n_rows,
        title=dict(
            text="<b>Metric-wise Model Comparison</b>",
            font=dict(size=20, color='#424242'),
            x=0.5,
            xanchor='center'
        ),
        margin=dict(t=70, b=30, l=30, r=30),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # Update all subplot axes
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            fig.update_xaxes(
                tickfont=dict(size=12, color='#424242'),
                showgrid=False,
                row=i, col=j
            )
            fig.update_yaxes(
                title_font=dict(size=14, color='#424242'),
                tickfont=dict(size=12, color='#424242'),
                showgrid=True,
                gridwidth=1,
                gridcolor='rgba(220,220,220,0.5)',
                row=i, col=j
            )
    
    return fig

def plot_performance_heatmap(model_results, metrics):
    """
    Creates a modern heatmap showing model performance across multiple metrics.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    metrics : list
        List of metrics to compare
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Get list of models
    model_names = list(model_results.keys())
    
    # Prepare data for heatmap
    heatmap_data = []
    
    for model_name in model_names:
        model_metrics = []
        for metric in metrics:
            if metric in model_results[model_name]["metrics"]:
                model_metrics.append(model_results[model_name]["metrics"][metric])
            else:
                model_metrics.append(np.nan)
        heatmap_data.append(model_metrics)
    
    # Convert to numpy array
    data = np.array(heatmap_data)
    
    # Normalize data for consistent coloring (within each metric column)
    normalized_data = np.zeros_like(data)
    for i, metric in enumerate(metrics):
        metric_values = data[:, i]
        valid_indices = ~np.isnan(metric_values)
        
        if np.any(valid_indices):
            valid_values = metric_values[valid_indices]
            min_val = np.min(valid_values)
            max_val = np.max(valid_values)
            
            # Check if metric is one where lower is better
            is_lower_better = metric.startswith(("Mean", "Log", "execution", "memory", "cpu"))
            
            if min_val != max_val:
                if is_lower_better:
                    # For metrics where lower is better, invert normalization
                    normalized_data[valid_indices, i] = 1 - ((valid_values - min_val) / (max_val - min_val))
                else:
                    # For metrics where higher is better, standard normalization
                    normalized_data[valid_indices, i] = (valid_values - min_val) / (max_val - min_val)
            else:
                normalized_data[valid_indices, i] = 0.5  # All values are the same
    
    # Create a custom colorscale that's more visually appealing
    colorscale = [
        [0, '#f7fbff'],  # Very light blue
        [0.2, '#deebf7'], # Light blue
        [0.4, '#c6dbef'], # Medium light blue
        [0.6, '#9ecae1'], # Medium blue
        [0.8, '#6baed6'], # Medium dark blue
        [0.9, '#4292c6'], # Dark blue
        [1, '#2171b5']    # Very dark blue
    ]
    
    # Create heatmap with improved styling
    fig = go.Figure(data=go.Heatmap(
        z=normalized_data,
        x=metrics,
        y=model_names,
        colorscale=colorscale,
        showscale=False,
        hoverongaps=False,
        hovertemplate='<b>%{y}</b><br>%{x}: %{customdata:.4f}<extra></extra>',
        customdata=data  # Use the original data for hover info
    ))
    
    # Add text annotations with improved styling
    for i, model in enumerate(model_names):
        for j, metric in enumerate(metrics):
            if not np.isnan(data[i][j]):
                # Determine text color based on cell value (darker cells get white text)
                text_color = 'white' if normalized_data[i][j] > 0.7 else 'black'
                
                # Format different metrics appropriately
                if metrics[j].startswith(("execution", "cpu", "memory")):
                    # For resource metrics, use fewer decimal places
                    text = f"{data[i][j]:.2f}"
                elif data[i][j] < 0.01:
                    # For very small values, use scientific notation
                    text = f"{data[i][j]:.2e}"
                else:
                    # For most metrics, use 4 decimal places
                    text = f"{data[i][j]:.4f}"
                    
                fig.add_annotation(
                    x=j,
                    y=i,
                    text=text,
                    showarrow=False,
                    font=dict(
                        color=text_color,
                        size=12,
                        family="Arial"
                    )
                )
    
    # Update layout with modern styling
    fig.update_layout(
        title={
            'text': "<b>Model Performance Comparison</b>",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': dict(
                size=20,
                color='#424242'
            )
        },
        xaxis={
            'title': None,
            'tickangle': -30,  # Angled labels for better readability
            'tickfont': dict(
                size=14,
                color='#424242'
            ),
            'showgrid': False
        },
        yaxis={
            'title': None,
            'tickfont': dict(
                size=14,
                color='#424242'
            ),
            'showgrid': False
        },
        plot_bgcolor='rgba(0,0,0,0)',  # Transparent background
        paper_bgcolor='rgba(0,0,0,0)',  # Transparent paper
        margin=dict(l=60, r=40, t=80, b=80),
        height=500,
        autosize=True
    )
    
    return fig

def plot_resource_performance(model_results, performance_metric):
    """
    Creates a scatter plot comparing model training time vs. performance.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    performance_metric : str
        Name of the performance metric to use
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Extract data for plotting
    models = []
    times = []
    metrics = []
    
    for model_name, result in model_results.items():
        if performance_metric in result["metrics"]:
            models.append(model_name)
            times.append(result["training_time"])
            metrics.append(result["metrics"][performance_metric])
    
    # Create dataframe
    df = pd.DataFrame({
        "Model": models,
        "Training Time (s)": times,
        performance_metric: metrics
    })
    
    # Determine if higher or lower values are better
    is_lower_better = performance_metric.startswith(("Mean", "Log"))
    
    # Create scatter plot
    fig = px.scatter(
        df,
        x="Training Time (s)",
        y=performance_metric,
        text="Model",
        size=[30] * len(df),  # Fixed size for all points
        color=performance_metric,
        color_continuous_scale="Blues_r" if is_lower_better else "Blues",
        title=f"Resource Usage vs. Performance ({performance_metric})"
    )
    
    # Update traces
    fig.update_traces(
        textposition="top center",
        marker=dict(line=dict(width=1, color='DarkSlateGrey'))
    )
    
    # Update layout
    fig.update_layout(
        xaxis=dict(
            title="Training Time (seconds)",
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242')
        ),
        yaxis=dict(
            title=performance_metric,
            title_font=dict(size=16, color='#424242'),
            tickfont=dict(size=14, color='#424242')
        ),
        height=500,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def plot_fairness_metrics(fairness_results):
    """
    Creates a heatmap visualization of fairness metrics across models.
    
    Parameters:
    -----------
    fairness_results : dict
        Dictionary where keys are model names and values are dictionaries of fairness metrics
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Check if we have data
    if not fairness_results:
        fig = go.Figure()
        fig.update_layout(title="No fairness metrics available")
        return fig
    
    # Extract model names and metric names
    model_names = list(fairness_results.keys())
    
    # Get all unique metric names across all models
    all_metrics = set()
    for model_metrics in fairness_results.values():
        all_metrics.update(model_metrics.keys())
    
    metric_names = sorted(list(all_metrics))
    
    # Create data for heatmap
    data = np.zeros((len(model_names), len(metric_names)))
    
    for i, model in enumerate(model_names):
        for j, metric in enumerate(metric_names):
            data[i, j] = fairness_results[model].get(metric, np.nan)
    
    # Create custom text for hover
    hover_text = [[f"{model}: {metric} = {data[i, j]:.4f}" 
                   if not np.isnan(data[i, j]) else f"{model}: {metric} = N/A" 
                   for j, metric in enumerate(metric_names)] 
                  for i, model in enumerate(model_names)]
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=data,
        x=metric_names,
        y=model_names,
        colorscale='Blues',
        hoverinfo='text',
        text=hover_text
    ))
    
    # Update layout
    fig.update_layout(
        title="Model Fairness Metrics Comparison",
        xaxis=dict(
            title="Fairness Metrics",
            tickangle=-45
        ),
        yaxis=dict(
            title="Models"
        ),
        height=400 + (len(model_names) * 25)
    )
    
    return fig

def plot_pareto_frontier(pareto_data):
    """
    Creates a 3D scatter plot showing the Pareto frontier of accuracy vs. time vs. memory.
    
    Parameters:
    -----------
    pareto_data : DataFrame
        DataFrame containing Pareto optimal points
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Check if we have data
    if pareto_data is None or len(pareto_data) == 0:
        fig = go.Figure()
        fig.update_layout(title="No Pareto frontier data available")
        return fig
    
    # Create color scale based on accuracy
    color_scale = pareto_data["Accuracy"]
    
    # Create 3D scatter plot
    fig = go.Figure(data=[go.Scatter3d(
        x=pareto_data["Accuracy"],
        y=pareto_data["Inference Time"],
        z=pareto_data["Memory Usage"],
        mode='markers',
        marker=dict(
            size=10,
            color=color_scale,
            colorscale='Viridis',
            opacity=0.8,
            colorbar=dict(
                title="Accuracy"
            )
        ),
        text=pareto_data["Model"],
        hovertemplate="<b>%{text}</b><br>" +
                      "Accuracy: %{x:.4f}<br>" +
                      "Inference Time: %{y:.4f} s<br>" +
                      "Memory Usage: %{z:.2f} MB<br>"
    )])
    
    # Add a mesh surface to represent Pareto frontier
    if len(pareto_data) >= 4:  # Need at least 4 points for a proper mesh
        try:
            from scipy.spatial import ConvexHull
            points = pareto_data[["Accuracy", "Inference Time", "Memory Usage"]].values
            hull = ConvexHull(points)
            
            # Get vertices of the convex hull
            vertices = hull.vertices
            
            # Add mesh
            x = points[hull.vertices, 0]
            y = points[hull.vertices, 1]
            z = points[hull.vertices, 2]
            
            fig.add_trace(go.Mesh3d(
                x=x, y=y, z=z,
                opacity=0.2,
                color='lightblue'
            ))
        except:
            # Fallback if ConvexHull calculation fails
            pass
    
    # Update layout
    fig.update_layout(
        title="Pareto Frontier: Accuracy vs. Inference Time vs. Memory Usage",
        scene=dict(
            xaxis_title="Accuracy (higher is better)",
            yaxis_title="Inference Time (s) (lower is better)",
            zaxis_title="Memory Usage (MB) (lower is better)",
            xaxis=dict(showgrid=True, gridcolor='lightgray'),
            yaxis=dict(showgrid=True, gridcolor='lightgray'),
            zaxis=dict(showgrid=True, gridcolor='lightgray')
        ),
        margin=dict(l=0, r=0, b=0, t=30)
    )
    
    return fig

def plot_violin_distribution(model_results, metric_name, cv_results=None):
    """
    Creates violin plots showing the distribution of a metric across models.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    metric_name : str
        Name of the metric to visualize
    cv_results : DataFrame, optional
        Cross-validation results from statistical analysis
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    # Set up with dark theme to match reference image
    fig = go.Figure()
    
    # Set up colors for the plot
    violin_colors = {
        'dark_blue': 'rgba(100, 200, 255, 0.6)',
        'light_blue': 'rgba(173, 216, 230, 0.7)'
    }
    
    # If we have cross-validation results, use them for distribution
    if cv_results is not None and metric_name in cv_results.columns:
        models = []
        metric_values = []
        
        # Extract metric values for each model across CV folds
        for model_name in cv_results.index.get_level_values(0).unique():
            model_data = cv_results.loc[model_name]
            for value in model_data[metric_name]:
                models.append(model_name)
                metric_values.append(value)
        
        # Create dataframe for plotting
        df = pd.DataFrame({
            "Model": models,
            metric_name: metric_values
        })
        
        # Create violin plot for each model with styling to match reference image
        for i, model_name in enumerate(df["Model"].unique()):
            subset = df[df["Model"] == model_name]
            color = violin_colors['light_blue'] if i % 2 == 0 else violin_colors['dark_blue']
            
            # Calculate statistics for annotations
            stats = {
                'min': subset[metric_name].min(),
                'max': subset[metric_name].max(),
                'mean': subset[metric_name].mean(),
                'median': subset[metric_name].median(),
                'q1': subset[metric_name].quantile(0.25),
                'q3': subset[metric_name].quantile(0.75),
                'lower_fence': subset[metric_name].min(),
                'upper_fence': subset[metric_name].max()
            }
            
            # Add the violin plot
            fig.add_trace(
                go.Violin(
                    x=subset["Model"],
                    y=subset[metric_name],
                    name=model_name,
                    fillcolor=color,
                    line_color='rgba(255,255,255,0.5)',
                    width=1.8,  # Make violins wider
                    box_visible=False,
                    meanline_visible=False,
                    points=False,
                    spanmode='hard',  # Control the violin span mode
                    scalemode='width',  # Scale the violin by width
                    hoverinfo='skip',
                    showlegend=False
                )
            )
            
            # Add annotation for max
            fig.add_annotation(
                x=model_name,
                y=stats['max'],
                text=f"({model_name}, max: {stats['max']:.6f})",
                showarrow=False,
                yshift=10,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
            
            # Add annotation for upper fence
            fig.add_annotation(
                x=model_name,
                y=stats['upper_fence'],
                text=f"({model_name}, upper fence: {stats['upper_fence']:.6f})",
                showarrow=False,
                yshift=-15,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
            
            # Add annotation for mean
            fig.add_annotation(
                x=model_name,
                y=stats['mean'],
                text=f"({model_name}, μ: {stats['mean']:.6f}, σ: {subset[metric_name].std():.6f})",
                showarrow=False,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
            
            # Add annotation for median
            fig.add_annotation(
                x=model_name,
                y=stats['median'],
                text=f"({model_name}, median: {stats['median']:.6f})",
                showarrow=False,
                yshift=20,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
            
            # Add annotation for lower fence
            fig.add_annotation(
                x=model_name,
                y=stats['lower_fence'],
                text=f"({model_name}, lower fence: {stats['lower_fence']:.6f})",
                showarrow=False,
                yshift=-10,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
            
            # Add annotation for min
            fig.add_annotation(
                x=model_name,
                y=stats['min'],
                text=f"({model_name}, min: {stats['min']:.6f})",
                showarrow=False,
                yshift=-30,
                font=dict(color='white', size=10),
                align='center',
                bgcolor='rgba(0,0,0,0.5)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                borderpad=3
            )
    else:
        # If no CV results, just plot single points for each model
        models = []
        metric_values = []
        
        for model_name, result in model_results.items():
            if metric_name in result["metrics"]:
                models.append(model_name)
                metric_values.append(result["metrics"][metric_name])
        
        # Create dataframe
        df = pd.DataFrame({
            "Model": models,
            metric_name: metric_values
        })
        
        # Create bar chart with dark styling when no CV data is available
        fig = px.bar(
            df, 
            x="Model", 
            y=metric_name,
            color="Model",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            text=metric_name,
            template="plotly_dark"
        )
        
        # Add text labels above bars
        fig.update_traces(
            texttemplate='%{text:.4f}',
            textposition='outside',
            marker_line_width=1.5,
            marker_line_color='rgba(255,255,255,0.3)',
            opacity=0.8
        )
    
    # Update layout with dark theme
    fig.update_layout(
        title=dict(
            text=f"Distribution of {metric_name}",
            font=dict(size=20, color='white'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title="Models",
            title_font=dict(size=16, color='white'),
            tickfont=dict(size=14, color='white'),
            showgrid=True,
            gridcolor='rgba(255, 255, 255, 0.1)',
            zeroline=False,
        ),
        yaxis=dict(
            title=metric_name,
            title_font=dict(size=16, color='white'),
            tickfont=dict(size=14, color='white'),
            showgrid=True,
            gridcolor='rgba(255, 255, 255, 0.1)',
            zeroline=False,
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(26,26,26,0)',
        height=500,
        margin=dict(l=40, r=40, t=80, b=80),
        template="plotly_dark"
    )
    
    return fig
