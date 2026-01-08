import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import scipy.stats as stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

class AdvancedVisualizer:
    """Advanced visualization class for model benchmarking with 3D plots and complex visualizations."""
    
    def __init__(self, results: Dict[str, Dict[str, Any]]):
        """Initialize the visualizer with model results.
        
        Parameters:
        -----------
        results : Dict
            Model results dictionary where keys are model names
        """
        self.results = results
        self.prepare_dataframes()
        
    def prepare_dataframes(self):
        """Prepare dataframes for visualization from results dictionary."""
        # Main metrics dataframe
        metrics_data = []
        for model_name, model_data in self.results.items():
            metrics = model_data.get("metrics", {})
            row = {"model": model_name}
            row.update(metrics)
            metrics_data.append(row)
        
        self.metrics_df = pd.DataFrame(metrics_data)
        
        # Resource usage dataframe
        resource_data = []
        for model_name, model_data in self.results.items():
            metrics = model_data.get("metrics", {})
            row = {
                "model": model_name,
                "execution_time": metrics.get("execution_time", 0),
                "memory_usage_mb": metrics.get("memory_usage_mb", 0),
                "cpu_usage": metrics.get("cpu_usage", 0),
                "accuracy": metrics.get("accuracy_mean", metrics.get("accuracy", 0)),
                "training_time": model_data.get("training_time", 0)
            }
            resource_data.append(row)
        
        self.resource_df = pd.DataFrame(resource_data)
    
    def plot_3d_performance_comparison(self) -> go.Figure:
        """Create a 3D scatter plot comparing accuracy vs. execution time vs. memory usage."""
        # Normalize values for bubble size
        scaler = MinMaxScaler()
        sizes = scaler.fit_transform(
            self.resource_df[["cpu_usage"]].fillna(0)
        ) * 30 + 10  # Scale to reasonable bubble sizes
        
        # Create custom hover text
        hover_text = [
            f"<b>{row['model']}</b><br>" +
            f"Accuracy: {row.get('accuracy', 0):.4f}<br>" +
            f"Execution Time: {row['execution_time']:.4f}s<br>" +
            f"Memory Usage: {row['memory_usage_mb']:.2f} MB<br>" +
            f"CPU Usage: {row['cpu_usage']:.2f}%"
            for _, row in self.resource_df.iterrows()
        ]
        
        # Create figure
        # Enhanced colorscale for better differentiation
        custom_colorscale = [
            [0.0, '#0d0887'],  # Dark purple for lowest values
            [0.1, '#46039f'],
            [0.2, '#7201a8'],
            [0.3, '#9c179e'],
            [0.4, '#bd3786'],
            [0.5, '#d8576b'],
            [0.6, '#ed7953'],
            [0.7, '#fb9f3a'],
            [0.8, '#fdca26'],
            [0.9, '#f0f921'],  # Bright yellow for highest values
            [1.0, '#ffffff']   # White for the very top
        ]
        
        # Normalize accuracy values to enhance color contrast
        min_accuracy = self.resource_df['accuracy'].min()
        max_accuracy = self.resource_df['accuracy'].max()
        accuracy_range = max_accuracy - min_accuracy
        
        # Apply a non-linear transformation to enhance small differences
        if accuracy_range > 0.01:  # Only if there's meaningful variation
            normalized_accuracy = (self.resource_df['accuracy'] - min_accuracy) / accuracy_range
            # Apply power transformation to emphasize differences
            enhanced_accuracy = normalized_accuracy ** 0.5  # Square root to stretch lower values
        else:
            # Fallback for very small variations
            enhanced_accuracy = self.resource_df['accuracy']
        
        fig = go.Figure(data=[go.Scatter3d(
            x=self.resource_df['accuracy'],
            y=self.resource_df['execution_time'],
            z=self.resource_df['memory_usage_mb'],
            text=self.resource_df['model'],
            customdata=self.resource_df['cpu_usage'],
            hovertemplate=hover_text,
            mode='markers+text',
            textposition='top center',
            marker=dict(
                size=sizes.flatten(),
                color=enhanced_accuracy,
                colorscale=custom_colorscale,
                opacity=0.9,
                colorbar=dict(
                    title="Accuracy",
                    tickvals=[0, 0.5, 1],
                    ticktext=[f"{min_accuracy:.4f}", f"{(min_accuracy + max_accuracy)/2:.4f}", f"{max_accuracy:.4f}"]
                ),
                symbol='circle',
                line=dict(color='black', width=1)
            ),
            name='Models'
        )])
        
        # Add axis labels and title
        fig.update_layout(
            title={
                'text': "3D Model Performance Comparison",
                'y':0.95,
                'x':0.5,
                'xanchor': 'center',
                'yanchor': 'top',
                'font': dict(size=20)
            },
            scene=dict(
                xaxis_title="Accuracy (higher is better)",
                yaxis_title="Execution Time (s) (lower is better)",
                zaxis_title="Memory Usage (MB) (lower is better)",
                xaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white", showbackground=True),
                yaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white", showbackground=True),
                zaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white", showbackground=True),
                camera=dict(
                    up=dict(x=0, y=0, z=1),
                    center=dict(x=0, y=0, z=0),
                    eye=dict(x=1.5, y=-1.5, z=1.2)
                ),
            ),
            margin=dict(l=0, r=0, b=0, t=50),
            legend=dict(
                font=dict(size=12),
                borderwidth=1
            )
        )
        
        return fig
    
    def plot_radar_chart(self, metrics: List[str] = None) -> go.Figure:
        """Create a radar chart comparing models across multiple metrics.
        
        Parameters:
        -----------
        metrics : list
            List of metrics to include in the radar chart
        """
        if metrics is None:
            # Use common classification metrics if available
            classification_metrics = [
                "accuracy_mean", "precision_mean", "recall_mean", 
                "f1_mean", "roc_auc_mean"
            ]
            available_metrics = self.metrics_df.columns.tolist()
            metrics = [m for m in classification_metrics if m in available_metrics]
            
            # If no classification metrics found, use any numeric metrics
            if not metrics:
                metrics = [c for c in available_metrics 
                          if c != "model" and pd.api.types.is_numeric_dtype(self.metrics_df[c])]
                
            # Limit to reasonable number
            metrics = metrics[:7] if len(metrics) > 7 else metrics
        
        # Create figure
        fig = go.Figure()
        
        # Add a trace for each model
        for _, row in self.metrics_df.iterrows():
            model_name = row["model"]
            # Extract metrics and handle missing values
            values = [row.get(metric, 0) for metric in metrics]
            # Close the polygon by repeating the first value
            values.append(values[0])
            
            # Add trace
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],  # Close the polygon
                fill='toself',
                name=model_name,
                opacity=0.7
            ))
        
        # Update layout
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            title="Model Performance Radar Chart",
            showlegend=True
        )
        
        return fig
    
    def plot_pareto_frontier_3d(self) -> go.Figure:
        """Create an advanced 3D visualization of the Pareto frontier."""
        # Prepare data
        df = self.resource_df.copy()
        
        # Calculate Pareto optimality
        # A model is on the frontier if no other model has better values in all three metrics
        pareto_mask = np.ones(len(df), dtype=bool)
        
        for i, row_i in df.iterrows():
            for j, row_j in df.iterrows():
                if i != j:
                    # Check if model j dominates model i
                    if (row_j['accuracy'] >= row_i['accuracy'] and
                        row_j['execution_time'] <= row_i['execution_time'] and
                        row_j['memory_usage_mb'] <= row_i['memory_usage_mb'] and
                        (row_j['accuracy'] > row_i['accuracy'] or
                         row_j['execution_time'] < row_i['execution_time'] or
                         row_j['memory_usage_mb'] < row_i['memory_usage_mb'])):
                        pareto_mask[i] = False
                        break
        
        # Create dataframes for Pareto and non-Pareto points
        pareto_df = df[pareto_mask].copy()
        non_pareto_df = df[~pareto_mask].copy()
        
        # Create 3D scatter plot
        fig = go.Figure()
        
        # Add Pareto optimal points (larger and highlighted)
        if not pareto_df.empty:
            # Create a gradient of reds to oranges for Pareto optimal points
            # based on accuracy to make them more distinguishable
            if len(pareto_df) > 1:
                pareto_colors = px.colors.sample_colorscale(
                    px.colors.sequential.Reds_r, 
                    [i/(len(pareto_df)-1) for i in range(len(pareto_df))]
                )
            else:
                pareto_colors = ['red']
                
            # Sort models by accuracy for consistent coloring
            pareto_df = pareto_df.sort_values(by='accuracy')
            
            fig.add_trace(go.Scatter3d(
                x=pareto_df['accuracy'],
                y=pareto_df['execution_time'],
                z=pareto_df['memory_usage_mb'],
                text=pareto_df['model'],
                mode='markers+text',
                textposition='top center',
                marker=dict(
                    size=16,
                    color=pareto_colors,
                    symbol='diamond',
                    line=dict(color='black', width=1.5)
                ),
                name='Pareto Optimal'
            ))
            
            # Add convex hull for Pareto surface if we have enough points
            if len(pareto_df) >= 4:
                try:
                    from scipy.spatial import ConvexHull
                    from itertools import combinations
                    
                    # Extract coordinates
                    points = pareto_df[['accuracy', 'execution_time', 'memory_usage_mb']].values
                    
                    # Calculate convex hull
                    hull = ConvexHull(points)
                    
                    # Extract simplices (triangles) from the hull
                    simplices = hull.simplices
                    
                    # Add a surface representing the Pareto frontier
                    fig.add_trace(go.Mesh3d(
                        x=points[hull.vertices, 0],
                        y=points[hull.vertices, 1],
                        z=points[hull.vertices, 2],
                        i=hull.simplices[:, 0],
                        j=hull.simplices[:, 1],
                        k=hull.simplices[:, 2],
                        opacity=0.3,
                        color='red',
                        name='Pareto Surface'
                    ))
                except Exception as e:
                    # Fallback if ConvexHull calculation fails
                    print(f"Convex hull calculation failed: {e}")
        
        # Add non-Pareto points with colors that distinguish them better
        if not non_pareto_df.empty:
            # Create a gradient of blues for non-Pareto points
            # based on accuracy to make them more distinguishable
            if len(non_pareto_df) > 1:
                # Sort models by accuracy for consistent coloring
                non_pareto_df = non_pareto_df.sort_values(by='accuracy')
                
                # Use a blue gradient for non-Pareto points
                non_pareto_colors = px.colors.sample_colorscale(
                    px.colors.sequential.Blues, 
                    [i/(len(non_pareto_df)-1) for i in range(len(non_pareto_df))]
                )
            else:
                non_pareto_colors = ['lightblue']
            
            fig.add_trace(go.Scatter3d(
                x=non_pareto_df['accuracy'],
                y=non_pareto_df['execution_time'],
                z=non_pareto_df['memory_usage_mb'],
                text=non_pareto_df['model'],
                mode='markers+text',
                textposition='bottom center',
                marker=dict(
                    size=8,
                    color=non_pareto_colors,
                    symbol='circle',
                    opacity=0.7,
                    line=dict(color='darkblue', width=0.5)
                ),
                name='Non-Pareto'
            ))
        
        # Update layout
        fig.update_layout(
            title="3D Pareto Frontier: Accuracy vs. Time vs. Memory",
            scene=dict(
                xaxis_title="Accuracy (higher is better)",
                yaxis_title="Execution Time (s) (lower is better)",
                zaxis_title="Memory Usage (MB) (lower is better)",
                xaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white"),
                yaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white"),
                zaxis=dict(backgroundcolor="rgb(230, 230, 230)", gridcolor="white"),
                camera=dict(
                    up=dict(x=0, y=0, z=1),
                    center=dict(x=0, y=0, z=0),
                    eye=dict(x=1.5, y=1.5, z=1.2)
                ),
            ),
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        return fig
    
    def plot_fairness_heatmap(self, fairness_results: Dict[str, Dict[str, float]]) -> go.Figure:
        """Create an advanced heatmap visualization of fairness metrics.
        
        Parameters:
        -----------
        fairness_results : dict
            Dictionary where keys are model names and values are dictionaries of fairness metrics
        """
        if not fairness_results:
            # Return empty plot with message if no data
            fig = go.Figure()
            fig.add_annotation(
                text="No fairness metrics available",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=20)
            )
            return fig
        
        # Convert to DataFrame for easier processing
        models = []
        metrics = []
        values = []
        
        for model, model_metrics in fairness_results.items():
            for metric, value in model_metrics.items():
                models.append(model)
                metrics.append(metric)
                values.append(value)
        
        df = pd.DataFrame({
            'Model': models,
            'Metric': metrics,
            'Value': values
        })
        
        # Get unique models and metrics
        unique_models = sorted(df['Model'].unique())
        unique_metrics = sorted(df['Metric'].unique())
        
        # Create matrix for heatmap
        z_data = np.zeros((len(unique_models), len(unique_metrics)))
        
        for i, model in enumerate(unique_models):
            for j, metric in enumerate(unique_metrics):
                subset = df[(df['Model'] == model) & (df['Metric'] == metric)]
                if not subset.empty:
                    z_data[i, j] = subset['Value'].values[0]
                else:
                    z_data[i, j] = np.nan
        
        # Create better labels for metrics
        metric_labels = [m.replace('_', ' ').title() for m in unique_metrics]
        
        # Choose colorscale based on the metrics
        # For fairness metrics, lower is often better
        colorscale = [
            [0, 'darkgreen'],
            [0.3, 'lightgreen'],
            [0.5, 'white'],
            [0.7, 'lightsalmon'],
            [1.0, 'darkred']
        ]
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=z_data,
            x=metric_labels,
            y=unique_models,
            colorscale=colorscale,
            colorbar=dict(
                title="Value",
                titleside="right",
                tickmode="array",
                tickvals=[np.min(z_data), np.max(z_data)],
                ticktext=["Better", "Worse"]
            ),
            hovertemplate='<b>Model:</b> %{y}<br><b>Metric:</b> %{x}<br><b>Value:</b> %{z:.4f}<extra></extra>'
        ))
        
        # Add annotations for the best values
        for j, metric in enumerate(unique_metrics):
            metric_values = z_data[:, j]
            best_idx = np.nanargmin(metric_values)  # For fairness, lower is better
            
            # Add a border around the best value
            fig.add_shape(
                type="rect",
                x0=j-0.5, y0=best_idx-0.5,
                x1=j+0.5, y1=best_idx+0.5,
                line=dict(color="black", width=2),
                fillcolor="rgba(0,0,0,0)"
            )
        
        # Update layout
        fig.update_layout(
            title="Fairness Metrics Comparison",
            xaxis=dict(
                title="Metrics",
                tickangle=-45
            ),
            yaxis=dict(
                title="Models"
            ),
            margin=dict(l=50, r=50, t=50, b=100)
        )
        
        return fig
    
    def plot_shap_summary(self, shap_values: np.ndarray, feature_names: List[str], 
                          model_name: str) -> plt.Figure:
        """Create a SHAP summary plot with enhanced styling.
        
        Parameters:
        -----------
        shap_values : numpy.ndarray
            SHAP values array
        feature_names : list
            List of feature names
        model_name : str
            Name of the model
        """
        try:
            import shap
            import matplotlib.pyplot as plt
            
            # Create a clean background
            plt.figure(figsize=(10, 8))
            ax = plt.gca()
            ax.set_facecolor('#f7f7f7')
            
            # Plot SHAP values
            shap.summary_plot(
                shap_values, 
                feature_names=feature_names,
                plot_type="bar",
                show=False
            )
            
            # Enhance the plot
            plt.title(f"SHAP Feature Importance for {model_name}", fontsize=15, pad=20)
            plt.tight_layout()
            
            # Return the figure for Streamlit to display
            return plt.gcf()
            
        except ImportError:
            # Return a message if SHAP is not available
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, "SHAP package not available", 
                   horizontalalignment='center',
                   verticalalignment='center',
                   transform=ax.transAxes,
                   fontsize=14)
            ax.set_axis_off()
            return fig
        except Exception as e:
            # Return error message for other exceptions
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, f"Error generating SHAP plot: {str(e)}", 
                   horizontalalignment='center',
                   verticalalignment='center',
                   transform=ax.transAxes,
                   fontsize=12,
                   wrap=True)
            ax.set_axis_off()
            return fig