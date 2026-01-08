import streamlit as st
import pandas as pd
import numpy as np
import os
import tempfile
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Import custom modules
from models import get_available_models, train_model, get_default_params
from metrics import evaluate_model, get_available_metrics
from visualization import (
    plot_model_comparison, plot_feature_importance, plot_confusion_matrices, 
    plot_residuals, plot_performance_heatmap, plot_violin_distribution,
    plot_metric_comparison_bars, plot_resource_performance
)
from advanced_visualizations import AdvancedVisualizer
from utils import load_data, get_file_extension, format_time
from preprocessing import detect_data_types, preprocess_data, encode_categorical_features
from statistical_analysis import perform_statistical_tests, perform_cross_validation, generate_ai_insights, match_results_with_recommendations
from fairness_metrics import evaluate_model_fairness, pareto_frontier_metrics
from model_recommender import ModelRecommender, get_dataset_overview, get_model_recommendations_overview

# Import SHAP for feature importance visualization if available
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Set page config
st.set_page_config(
    page_title="TabularBench - Model Benchmarking Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a modern look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        font-weight: 700;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    .stProgress > div > div > div > div {
        background-color: #1E88E5;
    }
    .css-18e3th9 {
        padding-top: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 3rem;
        white-space: pre-wrap;
        background-color: #F5F5F5;
        border-radius: 4px;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E88E5;
        color: white;
    }
    button[kind="primary"] {
        background-color: #1E88E5;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1E88E5;
    }
    .metric-label {
        font-size: 1rem;
        color: #424242;
    }
    .progress-step {
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #1E88E5;
    }
    .progress-step-inactive {
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #9E9E9E;
        opacity: 0.7;
    }
    .step-number {
        background-color: #1E88E5;
        color: white;
        width: 25px;
        height: 25px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-right: 0.5rem;
    }
    .step-number-inactive {
        background-color: #9E9E9E;
        color: white;
        width: 25px;
        height: 25px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "data" not in st.session_state:
    st.session_state.data = None
if "models" not in st.session_state:
    st.session_state.models = {}
if "results" not in st.session_state:
    st.session_state.results = {}
if "target" not in st.session_state:
    st.session_state.target = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = []
if "categorical_cols" not in st.session_state:
    st.session_state.categorical_cols = []
if "numerical_cols" not in st.session_state:
    st.session_state.numerical_cols = []
if "task_type" not in st.session_state:
    st.session_state.task_type = None
if "cv_results" not in st.session_state:
    st.session_state.cv_results = None
if "dataset_profile" not in st.session_state:
    st.session_state.dataset_profile = None
if "model_recommendations" not in st.session_state:
    st.session_state.model_recommendations = None
if "ai_insights" not in st.session_state:
    st.session_state.ai_insights = None
if "enhanced_recommendations" not in st.session_state:
    st.session_state.enhanced_recommendations = None

# Dictionary of metric explanations for tooltips
metric_explanations = {
    # Classification metrics
    "Accuracy": "The proportion of correctly classified instances out of total instances. Ranges from 0 to 1, with 1 being perfect classification.",
    "accuracy_mean": "The mean accuracy across all cross-validation folds. Higher values indicate better overall classification performance.",
    "accuracy_std": "The standard deviation of accuracy across cross-validation folds. Lower values indicate more consistent performance.",
    
    "Balanced Accuracy": "The average of recall obtained on each class. Useful for imbalanced datasets as it gives equal weight to each class.",
    
    "Precision": "The proportion of true positive predictions out of all positive predictions. Measures how many of the positive predictions were correct.",
    "precision_mean": "The mean precision across all cross-validation folds. Higher values indicate fewer false positive predictions.",
    "precision_std": "The standard deviation of precision across folds. Lower values indicate more consistent precision performance.",
    
    "Recall": "The proportion of true positive predictions out of all actual positives. Measures how many of the actual positives were identified.",
    "recall_mean": "The mean recall across all cross-validation folds. Higher values indicate better ability to find all positive instances.",
    "recall_std": "The standard deviation of recall across folds. Lower values indicate more consistent recall performance.",
    
    "F1 Score": "The harmonic mean of precision and recall. Provides a balance between precision and recall in a single metric.",
    "f1_mean": "The mean F1 score across all cross-validation folds. Higher values indicate better balance of precision and recall.",
    "f1_std": "The standard deviation of F1 scores across folds. Lower values indicate more consistent F1 performance.",
    
    "ROC AUC": "Area Under the Receiver Operating Characteristic Curve. Measures the ability to distinguish between classes. Ranges from 0.5 (random) to 1 (perfect).",
    "roc_auc_mean": "The mean ROC AUC across all cross-validation folds. Higher values indicate better discrimination ability.",
    "roc_auc_std": "The standard deviation of ROC AUC across folds. Lower values indicate more consistent discrimination performance.",
    
    "Log Loss": "Logarithmic loss. Measures the performance of a classification model where the prediction is a probability value. Lower values indicate better performance.",
    
    "Matthews Correlation Coefficient": "A correlation coefficient between the observed and predicted binary classifications. Ranges from -1 to +1 with +1 being perfect prediction.",
    
    # Regression metrics
    "Mean Squared Error": "The average of the squared differences between predicted and actual values. Lower values indicate better performance.",
    "Root Mean Squared Error": "The square root of the mean squared error. Provides an error measure in the same units as the target variable.",
    "Mean Absolute Error": "The average of the absolute differences between predicted and actual values. Less sensitive to outliers than MSE.",
    "Mean Absolute Percentage Error": "The average percentage difference between predicted and actual values. Useful for understanding relative error.",
    "R² Score": "The proportion of the variance in the target that is predictable from the features. Ranges from 0 to 1, with 1 being perfect prediction.",
    "Explained Variance": "The proportion of variance in the target that is explained by the model. Similar to R², but allows for bias in the predictions.",
    
    # Resource metrics
    "execution_time": "The time taken to make predictions, measured in seconds. Lower values indicate faster performance.",
    "memory_usage_mb": "The amount of additional memory used during prediction, measured in megabytes. Lower values indicate more memory-efficient models.",
    "cpu_usage": "The percentage of CPU utilized during prediction. Lower values indicate more CPU-efficient models.",
    "Training Time": "The time taken to train the model, measured in seconds. Lower values indicate faster training performance."
}

# Metric explanation tooltips - will be used to provide context for metrics
metric_explanations = {
    # Classification metrics
    "Accuracy": "The proportion of correct predictions (both true positives and true negatives) among the total number of cases examined.",
    "Balanced Accuracy": "The average of recall obtained on each class. Useful for imbalanced datasets as it gives equal weight to all classes.",
    "Precision": "The ratio of correctly predicted positive observations to the total predicted positives. Answers: 'Of all predicted positives, how many were actually positive?'",
    "Recall": "The ratio of correctly predicted positive observations to all observations in actual class. Answers: 'Of all actual positives, how many did we predict correctly?'",
    "F1 Score": "The harmonic mean of precision and recall. Provides a balance between precision and recall, especially useful for imbalanced datasets.",
    "ROC AUC": "Area Under the Receiver Operating Characteristic Curve. Represents the model's ability to discriminate between classes. Higher is better (1.0 is perfect).",
    "Log Loss": "Cross-entropy loss, measuring the performance of a classification model where the prediction is a probability value. Lower is better.",
    "Matthews Correlation Coefficient": "A correlation coefficient between the observed and predicted binary classifications, ranging from -1 to +1. +1 is perfect prediction, 0 is random prediction.",
    
    # Regression metrics
    "Mean Squared Error": "Average of the squared differences between predicted and actual values. Penalizes larger errors more. Lower is better.",
    "Root Mean Squared Error": "Square root of MSE. Easier to interpret as it's in the same unit as the target variable. Lower is better.",
    "Mean Absolute Error": "Average of the absolute differences between predicted and actual values. Less sensitive to outliers than MSE. Lower is better.",
    "Mean Absolute Percentage Error": "Average of absolute percentage errors. Gives a sense of error magnitude relative to the true values. Lower is better.",
    "R² Score": "Proportion of variance in the dependent variable that's predictable from the independent variables. 1.0 is perfect prediction; 0 means the model predicts no better than the mean.",
    "Explained Variance": "Proportion of variance in the dependent variable that's captured by the model. Similar to R², but doesn't penalize systematic offsets.",
    
    # Cross-validation metrics
    "accuracy_mean": "The average accuracy score across cross-validation folds. Higher values indicate better model performance.",
    "accuracy_std": "The standard deviation of accuracy scores across folds. Lower values indicate more consistent model performance.",
    "precision_mean": "The average precision score across cross-validation folds. Higher values indicate better positive prediction precision.",
    "precision_std": "The standard deviation of precision scores. Lower values indicate more consistent precision.",
    "recall_mean": "The average recall score across cross-validation folds. Higher values indicate better ability to find all positive samples.",
    "recall_std": "The standard deviation of recall scores. Lower values indicate more consistent recall.",
    "f1_mean": "The average F1 score across cross-validation folds. Higher values indicate better balance between precision and recall.",
    "f1_std": "The standard deviation of F1 scores. Lower values indicate more consistent F1 performance.",
    "roc_auc_mean": "The average ROC AUC score across cross-validation folds. Higher values indicate better classification performance.",
    "roc_auc_std": "The standard deviation of ROC AUC scores. Lower values indicate more consistent discrimination ability.",
    
    # Resource metrics
    "execution_time": "Time taken (in seconds) for the model to make predictions on the test set. Lower is better for real-time applications.",
    "memory_usage_mb": "Memory consumed (in MB) during model prediction. Lower values indicate more memory-efficient models.",
    "cpu_usage": "CPU utilization (%) during model prediction. Lower values indicate more CPU-efficient models.",
    "Training Time": "Time taken to train the model. Important for understanding the computational requirements of retraining models."
}

# Helper function to create a tooltip with explanation
def metric_tooltip(metric_name, explanation=None):
    """Creates a tooltip with an explanation for a metric"""
    if explanation is None:
        explanation = metric_explanations.get(metric_name, "No explanation available")
    
    return f"""
    <div style="display: inline-block; position: relative;">
        <span>{metric_name}</span>
        <span style="cursor: help; color: #1E88E5; margin-left: 5px;" title="{explanation}">ℹ️</span>
    </div>
    """

# Main title with custom styling
st.markdown('<h1 class="main-header">TabularBench</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">A Comprehensive Model Benchmarking Tool for Tabular Data</p>', unsafe_allow_html=True)

# Display info about available models
available_models = ["Random Forest", "XGBoost", "Gradient Boosting", "Logistic Regression/Linear Regression", "SVM"]

# Set model availability flags - for this environment we know these aren't available
lightgbm_available = False
catboost_available = False

with st.expander("ℹ️ Available Models Information"):
    st.markdown(f"**Available models:** {', '.join(available_models)}")
    
    if not lightgbm_available or not catboost_available:
        st.warning("Some models might not be available due to system dependencies.")
        if not lightgbm_available:
            st.markdown("- **LightGBM** requires additional system libraries and is currently unavailable.")
        if not catboost_available:
            st.markdown("- **CatBoost** requires additional system libraries and is currently unavailable.")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Select a page",
        ["Data Upload", "Data Preprocessing", "Model Selection", "Model Training", "Results & Visualization", "Statistical Analysis", "Model Recommender"]
    )

# Progress tracking - determine current step
current_step = 0
if page == "Data Upload":
    current_step = 1
elif page == "Data Preprocessing":
    current_step = 2
elif page == "Model Selection":
    current_step = 3
elif page == "Model Training":
    current_step = 4
elif page == "Results & Visualization":
    current_step = 5
elif page == "Statistical Analysis":
    current_step = 6
elif page == "Model Recommender":
    current_step = 7

# Display workflow progress
workflow_steps = [
    "Data Upload", 
    "Data Preprocessing", 
    "Model Selection", 
    "Model Training", 
    "Results & Visualization", 
    "Statistical Analysis",
    "Model Recommender"
]

# Create columns for step display
step_cols = st.columns(len(workflow_steps))

# Display steps
for i, (step, col) in enumerate(zip(workflow_steps, step_cols)):
    step_num = i + 1
    if step_num < current_step:
        # Completed step
        col.markdown(f"""
            <div class="progress-step">
                <span class="step-number">✓</span>
                <span>{step}</span>
            </div>
        """, unsafe_allow_html=True)
    elif step_num == current_step:
        # Current step
        col.markdown(f"""
            <div class="progress-step">
                <span class="step-number">{step_num}</span>
                <span><b>{step}</b></span>
            </div>
        """, unsafe_allow_html=True)
    else:
        # Future step
        col.markdown(f"""
            <div class="progress-step-inactive">
                <span class="step-number-inactive">{step_num}</span>
                <span>{step}</span>
            </div>
        """, unsafe_allow_html=True)

# Data Upload page
if page == "Data Upload":
    st.header("Data Upload")
    
    upload_col1, upload_col2 = st.columns([2, 1])
    
    with upload_col1:
        uploaded_file = st.file_uploader(
            "Upload your dataset (CSV, Excel, or JSON)",
            type=["csv", "xlsx", "xls", "json"],
            help="Upload your tabular data file. Supported formats: CSV, Excel, and JSON."
        )
        
        if uploaded_file is not None:
            try:
                # Save the file to a temporary location
                with tempfile.NamedTemporaryFile(delete=False, suffix=get_file_extension(uploaded_file.name)) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_filepath = tmp_file.name
                
                # Load the data
                df = load_data(tmp_filepath)
                
                # Clean up the temporary file
                os.unlink(tmp_filepath)
                
                # Store data in session state
                st.session_state.data = df
                
                # Detect data types
                categorical_cols, numerical_cols = detect_data_types(df)
                st.session_state.categorical_cols = categorical_cols
                st.session_state.numerical_cols = numerical_cols
                
                st.success(f"Data loaded successfully! Shape: {df.shape}")
            except Exception as e:
                st.error(f"Error loading data: {str(e)}")
    
    with upload_col2:
        st.subheader("Upload Instructions")
        st.markdown("""
        - Drag and drop your file or click to browse
        - Make sure your dataset has a target column
        - Large files may take a moment to process
        - Ensure your data is clean for best results
        """)
        
        # Sample datasets section
        st.subheader("Sample Datasets")
        st.markdown("You can try these sample datasets to test the tool:")
        
        sample_datasets = {
            "Iris (Classification)": "sample_data/iris_dataset.csv",
            "Wine (Classification)": "sample_data/wine_dataset.csv",
            "Breast Cancer (Binary Classification)": "sample_data/breast_cancer_dataset.csv",
            "Diabetes (Regression)": "sample_data/diabetes_dataset.csv"
        }
        
        selected_dataset = st.selectbox("Select a sample dataset", list(sample_datasets.keys()))
        
        if st.button("Load Sample Dataset"):
            try:
                # Load the selected dataset
                df = pd.read_csv(sample_datasets[selected_dataset])
                
                # Store data in session state
                st.session_state.data = df
                
                # Detect data types
                categorical_cols, numerical_cols = detect_data_types(df)
                st.session_state.categorical_cols = categorical_cols
                st.session_state.numerical_cols = numerical_cols
                
                st.success(f"Sample dataset '{selected_dataset}' loaded successfully! Shape: {df.shape}")
            except Exception as e:
                st.error(f"Error loading sample dataset: {str(e)}")
    
    if st.session_state.data is not None:
        st.subheader("Data Preview")
        st.dataframe(st.session_state.data.head(10))
        
        st.subheader("Data Description")
        st.write(f"Number of rows: {st.session_state.data.shape[0]}")
        st.write(f"Number of columns: {st.session_state.data.shape[1]}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Categorical Columns")
            st.write(", ".join(st.session_state.categorical_cols) if st.session_state.categorical_cols else "None detected")
        
        with col2:
            st.subheader("Numerical Columns")
            st.write(", ".join(st.session_state.numerical_cols) if st.session_state.numerical_cols else "None detected")
        
        # Basic stats
        st.subheader("Basic Statistics")
        st.dataframe(st.session_state.data.describe().T)

# Data Preprocessing page
elif page == "Data Preprocessing":
    st.header("Data Preprocessing")
    
    if st.session_state.data is None:
        st.warning("Please upload data first on the 'Data Upload' page.")
    else:
        # Target selection
        st.subheader("Target Variable Selection")
        target_col = st.selectbox(
            "Select the target variable",
            options=st.session_state.data.columns.tolist(),
            help="This is the variable you want to predict."
        )
        
        # Display target variable information
        if target_col:
            st.session_state.target = target_col
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("Target variable preview:")
                st.dataframe(st.session_state.data[target_col].head(10))
            
            with col2:
                if target_col in st.session_state.categorical_cols:
                    st.write(f"Target type: Categorical (Classification task)")
                    st.write(f"Number of classes: {st.session_state.data[target_col].nunique()}")
                    st.write("Class distribution:")
                    st.dataframe(st.session_state.data[target_col].value_counts().reset_index().rename(columns={"index": target_col, target_col: "Count"}))
                    st.session_state.task_type = "classification"
                    
                    # Create dataset profile for model recommender
                    try:
                        # Initialize the model recommender
                        recommender = ModelRecommender()
                        # Analyze dataset for classification
                        X = st.session_state.data.drop(columns=[target_col])
                        y = st.session_state.data[target_col]
                        dataset_profile = recommender.analyze_dataset(X, y, "classification")
                        # Store profile in session state
                        st.session_state.dataset_profile = dataset_profile
                    except Exception as e:
                        st.warning(f"Could not generate dataset profile: {str(e)}")
                else:
                    st.write(f"Target type: Numerical (Regression task)")
                    st.write(f"Min: {st.session_state.data[target_col].min()}")
                    st.write(f"Max: {st.session_state.data[target_col].max()}")
                    st.write(f"Mean: {st.session_state.data[target_col].mean()}")
                    st.session_state.task_type = "regression"
                    
                    # Create dataset profile for model recommender
                    try:
                        # Initialize the model recommender
                        recommender = ModelRecommender()
                        # Analyze dataset for regression
                        X = st.session_state.data.drop(columns=[target_col])
                        y = st.session_state.data[target_col]
                        dataset_profile = recommender.analyze_dataset(X, y, "regression")
                        # Store profile in session state
                        st.session_state.dataset_profile = dataset_profile
                    except Exception as e:
                        st.warning(f"Could not generate dataset profile: {str(e)}")
        
        # Feature selection
        st.subheader("Feature Selection")
        all_features = [col for col in st.session_state.data.columns if col != st.session_state.target]
        
        selected_features = st.multiselect(
            "Select features to include in the model",
            options=all_features,
            default=all_features,
            help="These are the variables that will be used to predict the target variable."
        )
        
        st.session_state.feature_cols = selected_features
        
        # Preprocessing options
        st.subheader("Preprocessing Options")
        
        preprocessing_options = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            preprocessing_options["handle_missing"] = st.checkbox("Handle missing values", value=True)
            preprocessing_options["normalize"] = st.checkbox("Normalize numerical features", value=True)
            preprocessing_options["remove_outliers"] = st.checkbox("Remove outliers (IQR method)", value=False)
        
        with col2:
            preprocessing_options["encode_method"] = st.radio(
                "Categorical encoding method",
                options=["One-Hot Encoding", "Label Encoding", "None"],
                index=0
            )
            preprocessing_options["feature_scaling"] = st.radio(
                "Feature scaling method",
                options=["StandardScaler", "MinMaxScaler", "None"],
                index=0
            )
        
        # Train-test split
        st.subheader("Train-Test Split")
        test_size = st.slider("Test set size (%)", 10, 50, 20, 5) / 100
        random_state = st.number_input("Random state", 0, 999, 42, 1)
        
        # Check if preprocessing can be performed
        if st.button("Preprocess Data"):
            if not st.session_state.target:
                st.error("Please select a target variable.")
            elif not st.session_state.feature_cols:
                st.error("Please select at least one feature.")
            else:
                # Start preprocessing
                with st.spinner("Preprocessing data..."):
                    # Extract features and target
                    X = st.session_state.data[st.session_state.feature_cols]
                    y = st.session_state.data[st.session_state.target]
                    
                    # Preprocess data
                    X_processed = preprocess_data(
                        X, 
                        categorical_cols=[col for col in st.session_state.categorical_cols if col in st.session_state.feature_cols],
                        numerical_cols=[col for col in st.session_state.numerical_cols if col in st.session_state.feature_cols],
                        options=preprocessing_options
                    )
                    
                    # Train-test split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_processed, y, test_size=test_size, random_state=random_state
                    )
                    
                    # Store in session state
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.preprocessing_options = preprocessing_options
                    
                    st.success("Data preprocessing completed!")
                    
                    # Display shapes
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"Training set shape: {X_train.shape}")
                    with col2:
                        st.write(f"Test set shape: {X_test.shape}")

# Model Selection page
elif page == "Model Selection":
    st.header("Model Selection")
    
    if st.session_state.data is None:
        st.warning("Please upload data first on the 'Data Upload' page.")
    elif not hasattr(st.session_state, "X_train"):
        st.warning("Please preprocess your data first on the 'Data Preprocessing' page.")
    else:
        # Get available models based on the task type
        available_models = get_available_models(st.session_state.task_type)
        
        # Model selection
        st.subheader("Select Models for Benchmarking")
        
        # Group models by library
        sklearn_models = ["Random Forest", "Gradient Boosting", "Logistic Regression", "Linear Regression", "Ridge Regression", "Lasso Regression", "SVM"]
        xgboost_models = ["XGBoost"]
        lightgbm_models = ["LightGBM"] if "LightGBM" in available_models else []
        catboost_models = ["CatBoost"] if "CatBoost" in available_models else []
        
        model_selections = {}
        
        # Create a cleaner model selection interface with grouped models
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### scikit-learn")
            for model_name in sklearn_models:
                if model_name in available_models:
                    model_selections[model_name] = {}
                    model_selections[model_name]["selected"] = st.checkbox(f"• {model_name}", value=True, key=f"select_{model_name}")
            
            if lightgbm_models:
                st.markdown("### LightGBM")
                for model_name in lightgbm_models:
                    model_selections[model_name] = {}
                    model_selections[model_name]["selected"] = st.checkbox(f"• {model_name}", value=True, key=f"select_{model_name}")
        
        with col2:
            st.markdown("### XGBoost")
            for model_name in xgboost_models:
                model_selections[model_name] = {}
                model_selections[model_name]["selected"] = st.checkbox(f"• {model_name}", value=True, key=f"select_{model_name}")
                
            if catboost_models:
                st.markdown("### CatBoost")
                for model_name in catboost_models:
                    model_selections[model_name] = {}
                    model_selections[model_name]["selected"] = st.checkbox(f"• {model_name}", value=True, key=f"select_{model_name}")
        
        # Advanced model configuration
        st.markdown("### Model Hyperparameters")
        st.markdown("Expand to configure model hyperparameters:")
        
        for model_name, model_class in available_models.items():
            if model_name in model_selections and model_selections[model_name]["selected"]:
                # Create expander for each selected model
                with st.expander(f"{model_name} Configuration"):
                    # Get default parameters for the model
                    default_params = get_default_params(model_name, st.session_state.task_type)
                    
                    # Create input fields for each parameter
                    model_params = {}
                    
                    for param_name, param_value in default_params.items():
                        # Generate a unique key for each input widget
                        widget_key = f"{model_name}_{param_name}_{hash(str(param_value))}"
                        
                        if isinstance(param_value, bool):
                            model_params[param_name] = st.checkbox(param_name, value=param_value, key=widget_key)
                        elif isinstance(param_value, int):
                            model_params[param_name] = st.number_input(param_name, value=param_value, key=widget_key)
                        elif isinstance(param_value, float):
                            model_params[param_name] = st.number_input(param_name, value=param_value, format="%.4f", key=widget_key)
                        elif isinstance(param_value, str):
                            # If it's a string parameter, provide options if known
                            if param_name == "objective" and st.session_state.task_type == "classification":
                                model_params[param_name] = st.selectbox(param_name, ["binary:logistic", "multi:softprob"], index=0, key=widget_key)
                            elif param_name == "objective" and st.session_state.task_type == "regression":
                                model_params[param_name] = st.selectbox(param_name, ["reg:squarederror", "reg:linear"], index=0, key=widget_key)
                            else:
                                model_params[param_name] = st.text_input(param_name, value=param_value, key=widget_key)
                    
                    model_selections[model_name]["params"] = model_params
        
        # Store model selections in session state
        if st.button("Save Model Selections"):
            st.session_state.model_selections = model_selections
            selected_count = sum(1 for model in model_selections.values() if model["selected"])
            
            if selected_count == 0:
                st.error("Please select at least one model for benchmarking.")
            else:
                st.success(f"Model configurations saved! {selected_count} model(s) selected for benchmarking.")

# Model Training page
elif page == "Model Training":
    st.header("Model Training")
    
    if st.session_state.data is None:
        st.warning("Please upload data first on the 'Data Upload' page.")
    elif not hasattr(st.session_state, "X_train"):
        st.warning("Please preprocess your data first on the 'Data Preprocessing' page.")
    elif not hasattr(st.session_state, "model_selections"):
        st.warning("Please select models first on the 'Model Selection' page.")
    else:
        # Select metrics
        st.subheader("Select Evaluation Metrics")
        
        available_metrics = get_available_metrics(st.session_state.task_type)
        selected_metrics = st.multiselect(
            "Choose metrics for model evaluation",
            options=list(available_metrics.keys()),
            default=list(available_metrics.keys())[0:3]
        )
        
        st.session_state.selected_metrics = selected_metrics
        
        # Train models button
        if st.button("Train Models"):
            selected_models = {name: config for name, config in st.session_state.model_selections.items() if config["selected"]}
            
            if not selected_models:
                st.error("Please select at least one model for training.")
            else:
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Results storage
                training_results = {}
                
                # Train each model
                total_models = len(selected_models)
                
                for i, (model_name, model_config) in enumerate(selected_models.items()):
                    status_text.text(f"Training {model_name}...")
                    
                    start_time = time.time()
                    
                    try:
                        # Train model
                        model = train_model(
                            model_name, 
                            model_config["params"], 
                            st.session_state.X_train, 
                            st.session_state.y_train,
                            st.session_state.task_type
                        )
                        
                        # Evaluate model
                        metrics_results = evaluate_model(
                            model, 
                            st.session_state.X_test, 
                            st.session_state.y_test,
                            selected_metrics,
                            st.session_state.task_type
                        )
                        
                        training_time = time.time() - start_time
                        
                        # Store results
                        training_results[model_name] = {
                            "model": model,
                            "metrics": metrics_results,
                            "training_time": training_time
                        }
                        
                        # Update progress
                        progress_bar.progress((i + 1) / total_models)
                        status_text.text(f"Completed {i + 1}/{total_models}: {model_name}")
                        
                    except Exception as e:
                        st.error(f"Error training {model_name}: {str(e)}")
                
                # Store results in session state
                st.session_state.results = training_results
                
                # Complete
                progress_bar.progress(1.0)
                status_text.text("All models trained successfully!")
                
                # Display results table
                st.subheader("Training Results Summary")
                
                # Create results dataframe
                results_data = []
                
                for model_name, result in training_results.items():
                    model_result = {"Model": model_name}
                    model_result.update(result["metrics"])
                    model_result["Training Time"] = format_time(result["training_time"])
                    results_data.append(model_result)
                
                if results_data:
                    results_df = pd.DataFrame(results_data)
                    st.dataframe(results_df)
                else:
                    st.warning("No models were successfully trained.")

# Results & Visualization page
elif page == "Results & Visualization":
    st.markdown('<h1 style="font-size: 1.8rem; font-weight: 600; color: #1E88E5;">Results & Visualization</h1>', unsafe_allow_html=True)
    
    if not hasattr(st.session_state, "results") or not st.session_state.results:
        st.warning("Please train models first on the 'Model Training' page.")
    else:
        # Tabs for different visualizations with modern styling
        viz_tabs = st.tabs([
            "📊 Model Overview", 
            "📈 Advanced Visualizations", 
            "🔍 Feature Importance", 
            "⚖️ Fairness & Pareto Analysis",
            "📉 Model Details"
        ])
        
        # Model Comparison tab
        with viz_tabs[0]:
            st.markdown('<h3 style="font-size: 1.5rem; color: #1E88E5;">Model Performance Summary</h3>', unsafe_allow_html=True)
            
            # Select metric for comparison
            model_results = st.session_state.results
            available_metrics = set()
            
            for model_name, result in model_results.items():
                available_metrics.update(result["metrics"].keys())
            
            # Convert to sorted list for consistent display
            available_metrics = sorted(list(available_metrics))
            
            # Create metric cards for different categories
            metric_cols = st.columns(3)
            
            # Create results dataframe
            results_data = []
            
            for model_name, result in model_results.items():
                model_result = {"Model": model_name}
                model_result.update(result["metrics"])
                model_result["Training Time"] = format_time(result["training_time"])
                if "execution_time" in result["metrics"]:
                    model_result["execution_time"] = result["metrics"]["execution_time"]
                if "memory_usage_mb" in result["metrics"]:
                    model_result["memory_usage_mb"] = result["metrics"]["memory_usage_mb"]
                if "cpu_usage" in result["metrics"]:
                    model_result["cpu_usage"] = result["metrics"]["cpu_usage"]
                if "accuracy_mean" in result["metrics"]:
                    model_result["accuracy_mean"] = result["metrics"]["accuracy_mean"]
                    model_result["accuracy_std"] = result["metrics"]["accuracy_std"]
                if "precision_mean" in result["metrics"]:
                    model_result["precision_mean"] = result["metrics"]["precision_mean"]
                    model_result["precision_std"] = result["metrics"]["precision_std"]
                if "recall_mean" in result["metrics"]:
                    model_result["recall_mean"] = result["metrics"]["recall_mean"]
                    model_result["recall_std"] = result["metrics"]["recall_std"]
                if "f1_mean" in result["metrics"]:
                    model_result["f1_mean"] = result["metrics"]["f1_mean"] 
                    model_result["f1_std"] = result["metrics"]["f1_std"]
                if "roc_auc_mean" in result["metrics"]:
                    model_result["roc_auc_mean"] = result["metrics"]["roc_auc_mean"]
                    model_result["roc_auc_std"] = result["metrics"]["roc_auc_std"]
                results_data.append(model_result)
            
            if results_data:
                # Convert to DataFrame for better display
                results_df = pd.DataFrame(results_data)
                
                # Find best model by different criteria
                try:
                    # Best overall accuracy (if classification)
                    if "Accuracy" in available_metrics:
                        best_accuracy_model = results_df.loc[results_df["Accuracy"].idxmax()]
                        with metric_cols[0]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Best Accuracy</div>
                                <div class="metric-value">{best_accuracy_model["Accuracy"]:.4f}</div>
                                <div>{best_accuracy_model["Model"]}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Fastest model
                    if "execution_time" in results_df.columns:
                        fastest_model = results_df.loc[results_df["execution_time"].idxmin()]
                        with metric_cols[1]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Fastest Model</div>
                                <div class="metric-value">{fastest_model["execution_time"]:.4f}s</div>
                                <div>{fastest_model["Model"]}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Most efficient model (memory)
                    if "memory_usage_mb" in results_df.columns:
                        efficient_model = results_df.loc[results_df["memory_usage_mb"].idxmin()]
                        with metric_cols[2]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Most Memory Efficient</div>
                                <div class="metric-value">{efficient_model["memory_usage_mb"]:.2f} MB</div>
                                <div>{efficient_model["Model"]}</div>
                            </div>
                            """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error calculating best models: {str(e)}")
                
                # Allow user to select primary comparison metric
                comparison_metric = st.selectbox(
                    "Select metric for primary comparison",
                    options=available_metrics,
                    index=0,
                    help="Choose the main metric to compare models by"
                )
                
                # Generate comparison plot
                if comparison_metric:
                    fig = plot_model_comparison(model_results, comparison_metric)
                    fig.update_layout(
                        plot_bgcolor='#F8F9FA',
                        paper_bgcolor='#F8F9FA',
                        font=dict(family="Arial, sans-serif", size=14),
                        margin=dict(l=40, r=40, t=60, b=40),
                        height=500
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display results table with highlights
                    st.markdown('<h3 style="font-size: 1.3rem; color: #424242;">Detailed Performance Metrics</h3>', unsafe_allow_html=True)
                    
                    # Create a view with key metrics
                    display_df = results_df.copy()
                    
                    if "accuracy_mean" in display_df.columns:
                        # Special formatting for advanced metrics
                        st.markdown("### Cross-Validation Metrics")
                        
                        # Show explanation of cross-validation metrics
                        with st.expander("ℹ️ About Cross-Validation Metrics"):
                            st.markdown("""
                            **Cross-validation metrics** provide a more robust evaluation of model performance by training and testing the model on different subsets of data multiple times.
                            
                            * **Mean values** represent the average performance across all cross-validation folds. Higher values generally indicate better performance (except for error metrics where lower is better).
                            * **Standard deviation (std) values** indicate how consistent the model's performance is across different data subsets. Lower values indicate more stable model performance.
                            
                            Hover over any metric name to see a detailed explanation.
                            """)
                        
                        # Create a clean DataFrame with just CV metrics
                        cv_metrics = ["Model", 
                                     "accuracy_mean", "accuracy_std", 
                                     "precision_mean", "precision_std", 
                                     "recall_mean", "recall_std", 
                                     "f1_mean", "f1_std"]
                        
                        if "roc_auc_mean" in display_df.columns:
                            cv_metrics.extend(["roc_auc_mean", "roc_auc_std"])
                        
                        cv_metrics = [m for m in cv_metrics if m in display_df.columns]
                        cv_df = display_df[cv_metrics].copy()
                        
                        # Add a prominent Key Classification Metrics section
                        if st.session_state.task_type == "classification":
                            st.markdown("### 🎯 Key Classification Metrics")
                            
                            # Create a copy of display_df with just numeric values for finding best models
                            numeric_df = display_df.copy()
                            
                            # Get the key metrics means for highlighting
                            key_metrics = ["accuracy_mean", "precision_mean", "recall_mean", "f1_mean"]
                            if "roc_auc_mean" in display_df.columns:
                                key_metrics.append("roc_auc_mean")
                            
                            # Create metric cards in a row
                            metric_cols = st.columns(len(key_metrics))
                            
                            # For each key metric, show the best model and its value
                            for i, metric in enumerate(key_metrics):
                                if metric in numeric_df.columns:
                                    # Get best model for this metric
                                    best_idx = numeric_df[metric].idxmax()
                                    best_model = numeric_df.loc[best_idx, "Model"]
                                    best_value = numeric_df.loc[best_idx, metric]
                                    
                                    # Clean metric name for display
                                    display_name = metric.replace("_mean", "").title()
                                    
                                    # Create metric card
                                    with metric_cols[i]:
                                        st.markdown(f"""
                                        <div style='background-color: #f0f8ff; padding: 10px; border-radius: 5px; border-left: 5px solid #1E88E5;'>
                                            <div style='font-size: 0.9rem; color: #555;'>{display_name}</div>
                                            <div style='font-size: 1.4rem; font-weight: bold; color: #1E88E5;'>{best_value:.4f}</div>
                                            <div style='font-size: 0.8rem;'>Best: {best_model}</div>
                                        </div>
                                        """, unsafe_allow_html=True)
                            
                            st.markdown("---")
                        
                        st.markdown("### Detailed Cross-Validation Metrics")
                        
                        # Format the values for detailed table
                        for col in cv_df.columns:
                            if col != "Model":
                                if col.endswith("_mean"):
                                    cv_df[col] = cv_df[col].map(lambda x: f"{x:.4f}" if pd.notnull(x) else "N/A")
                                elif col.endswith("_std"):
                                    cv_df[col] = cv_df[col].map(lambda x: f"±{x:.4f}" if pd.notnull(x) else "N/A")
                        
                        # Create a header row with tooltips
                        header_cols = st.columns(len(cv_metrics))
                        for i, metric in enumerate(cv_metrics):
                            if metric != "Model":
                                header_cols[i].markdown(metric_tooltip(metric), unsafe_allow_html=True)
                        
                        st.dataframe(cv_df, use_container_width=True)
                    
                        # Resource metrics in a separate table
                        st.markdown("### Resource Usage Metrics")
                        
                        # Show explanation of resource metrics
                        with st.expander("ℹ️ About Resource Usage Metrics"):
                            st.markdown("""
                            **Resource usage metrics** help you understand the computational cost of using each model.
                            
                            * **Execution Time**: How long the model takes to make predictions. Important for real-time applications.
                            * **Memory Usage**: How much memory (RAM) the model requires when making predictions.
                            * **CPU Usage**: The percentage of CPU resources utilized during prediction.
                            
                            Models with lower resource requirements may be preferable in production environments with limited resources, even if they have slightly lower performance metrics.
                            """)
                            
                        resource_metrics = ["Model", "execution_time", "memory_usage_mb", "cpu_usage"]
                        resource_metrics = [m for m in resource_metrics if m in display_df.columns]
                        
                        if len(resource_metrics) > 1:  # Ensure we have more than just "Model"
                            resource_df = display_df[resource_metrics].copy()
                            
                            # Format the values
                            if "execution_time" in resource_df.columns:
                                resource_df["execution_time"] = resource_df["execution_time"].map(lambda x: f"{x:.4f}s" if pd.notnull(x) else "N/A")
                            if "memory_usage_mb" in resource_df.columns:
                                resource_df["memory_usage_mb"] = resource_df["memory_usage_mb"].map(lambda x: f"{x:.2f} MB" if pd.notnull(x) else "N/A")
                            if "cpu_usage" in resource_df.columns:
                                resource_df["cpu_usage"] = resource_df["cpu_usage"].map(lambda x: f"{x:.2f}%" if pd.notnull(x) else "N/A")
                            
                            # Create header row with tooltips
                            header_cols = st.columns(len(resource_metrics))
                            for i, metric in enumerate(resource_metrics):
                                if metric != "Model":
                                    header_cols[i].markdown(metric_tooltip(metric), unsafe_allow_html=True)
                            
                            st.dataframe(resource_df, use_container_width=True)
                    else:
                        # For non-CV metrics, show the standard display with tooltips for common metrics
                        # First display metric tooltips
                        metric_cols = st.columns(min(5, len(results_df.columns)))
                        metric_index = 0
                        for col in results_df.columns:
                            if col != "Model" and col in metric_explanations and metric_index < len(metric_cols):
                                metric_cols[metric_index].markdown(metric_tooltip(col), unsafe_allow_html=True)
                                metric_index += 1
                        
                        st.dataframe(results_df, use_container_width=True)
        
        # Advanced Comparisons tab
        with viz_tabs[1]:
            st.subheader("Advanced Model Comparisons")
            
            # Add explanation for advanced comparisons
            with st.expander("ℹ️ About Advanced Visualizations"):
                st.markdown("""
                **Advanced visualizations** help you understand the differences between models more deeply:
                
                * **Metric-wise Comparison**: Shows how models compare across individual metrics with easy-to-read bar charts.
                * **Performance Heatmap**: Provides a color-coded view of all metrics at once, making it easy to spot the overall best models.
                * **Resource vs. Performance**: Plots performance against resource usage to identify efficient models.
                * **Metric Distribution**: Shows the variation in performance across cross-validation folds to assess model stability.
                """)
                
            # Sub-tabs for different comparison types
            advanced_viz_tabs = st.tabs([
                "Metric-wise Comparison", 
                "Performance Heatmap",
                "Resource vs. Performance",
                "Metric Distribution"
            ])
            
            # Metric-wise Comparison tab
            with advanced_viz_tabs[0]:
                st.subheader("Metric-wise Comparison Bars")
                st.markdown("Compare models across individual performance metrics, highlighting differences in performance.")
                
                # Add quick metric selection for classification
                if st.session_state.task_type == "classification":
                    st.markdown("#### 🎯 Key Classification Metrics")
                    
                    # Filter out available classification metrics
                    classification_metrics = []
                    key_metrics_map = {
                        "accuracy_mean": "Accuracy",
                        "precision_mean": "Precision", 
                        "recall_mean": "Recall", 
                        "f1_mean": "F1 Score", 
                        "roc_auc_mean": "ROC AUC"
                    }
                    
                    for metric in key_metrics_map:
                        if metric in available_metrics:
                            classification_metrics.append(metric)
                    
                    # Create metric selection buttons
                    cols = st.columns(len(classification_metrics))
                    metric_buttons = {}
                    
                    for i, metric in enumerate(classification_metrics):
                        display_name = key_metrics_map[metric]
                        metric_buttons[metric] = cols[i].button(
                            f"{display_name}", 
                            key=f"btn_{metric}",
                            help=f"Add {display_name} to the comparison"
                        )
                    
                    # Select all button
                    if st.button("📊 Select All Classification Metrics"):
                        default_metrics = classification_metrics
                    else:
                        # Set defaults based on button selections
                        default_metrics = []
                        for metric, selected in metric_buttons.items():
                            if selected:
                                default_metrics.append(metric)
                        
                        # If nothing selected, use first few metrics
                        if not default_metrics:
                            default_metrics = available_metrics[:min(4, len(available_metrics))]
                else:
                    default_metrics = available_metrics[:min(4, len(available_metrics))]
                
                with st.expander("💡 How to use this visualization"):
                    st.markdown("""
                    This visualization shows how each model performs across different metrics in a bar chart format.
                    
                    **Tips**:
                    * Select metrics that are most important for your specific use case
                    * Look for models that perform well across multiple metrics
                    * Pay attention to the scale on the y-axis, as small differences may be exaggerated
                    """)
                
                # Select metrics for comparison
                selected_metrics = st.multiselect(
                    "Select metrics to compare",
                    options=available_metrics,
                    default=default_metrics,
                    help="Choose up to 6 metrics for the best visualization"
                )
                
                if selected_metrics:
                    try:
                        fig = plot_metric_comparison_bars(model_results, selected_metrics)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating metric comparison: {str(e)}")
            
            # Performance Heatmap tab
            with advanced_viz_tabs[1]:
                st.subheader("Model Performance Heatmap")
                st.markdown("A color-coded heatmap showing relative performance across all key metrics.")
                
                # Add quick selection for classification metrics in heatmap
                if st.session_state.task_type == "classification":
                    # Define key classification metrics
                    key_metrics_map = {
                        "accuracy_mean": "Accuracy",
                        "precision_mean": "Precision", 
                        "recall_mean": "Recall", 
                        "f1_mean": "F1 Score", 
                        "roc_auc_mean": "ROC AUC"
                    }
                    
                    # Find which ones are available
                    available_class_metrics = [m for m in key_metrics_map.keys() if m in available_metrics]
                    
                    # Only show classification metrics section if we have them
                    if available_class_metrics:
                        st.markdown("#### 🎯 Classification Metrics")
                        
                        # Quick button for selecting all classification metrics
                        if st.button("📊 Select All Classification Metrics", key="heatmap_class_btn"):
                            heatmap_default = available_class_metrics
                        else:
                            heatmap_default = available_metrics[:min(5, len(available_metrics))]
                    else:
                        heatmap_default = available_metrics[:min(5, len(available_metrics))]
                else:
                    heatmap_default = available_metrics[:min(5, len(available_metrics))]
                
                # Select metrics for heatmap
                heatmap_metrics = st.multiselect(
                    "Select metrics for heatmap",
                    options=available_metrics,
                    default=heatmap_default,
                    key="heatmap_metrics",
                    help="Choose metrics to include in the heatmap"
                )
                
                if heatmap_metrics:
                    try:
                        fig = plot_performance_heatmap(model_results, heatmap_metrics)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating performance heatmap: {str(e)}")
            
            # Resource vs. Performance tab
            with advanced_viz_tabs[2]:
                st.subheader("Resource Usage vs. Performance")
                st.markdown("Compare training time against model performance.")
                
                # Select metric for scatter plot
                resource_metric = st.selectbox(
                    "Select performance metric",
                    options=available_metrics,
                    index=0,
                    key="resource_metric",
                    help="Choose the performance metric to plot against training time"
                )
                
                if resource_metric:
                    try:
                        fig = plot_resource_performance(model_results, resource_metric)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating resource vs. performance plot: {str(e)}")
            
            # Metric Distribution tab
            with advanced_viz_tabs[3]:
                st.subheader("Metric Distribution (Violin Plots)")
                st.markdown("For metrics with multiple values per model, this plot shows the distribution and variability.")
                
                # Check if we have cross-validation results
                has_cv_results = hasattr(st.session_state, "cv_results") and st.session_state.cv_results is not None
                
                if not has_cv_results:
                    st.info("For a more detailed distribution plot, run the Statistical Analysis with cross-validation first. Currently showing single points per model.")
                
                # For classification, provide quick access to key metrics
                if st.session_state.task_type == "classification":
                    # Define key classification metrics
                    key_metrics_map = {
                        "accuracy_mean": "Accuracy",
                        "precision_mean": "Precision", 
                        "recall_mean": "Recall", 
                        "f1_mean": "F1 Score", 
                        "roc_auc_mean": "ROC AUC"
                    }
                    
                    # Find which ones are available
                    available_class_metrics = [m for m in key_metrics_map.keys() if m in available_metrics]
                    
                    # Only show classification metrics section if we have them
                    if available_class_metrics:
                        st.markdown("#### 🎯 Classification Metrics")
                        
                        # Create button row for each available metric
                        cols = st.columns(len(available_class_metrics))
                        metric_selected = None
                        
                        for i, metric in enumerate(available_class_metrics):
                            display_name = key_metrics_map[metric]
                            if cols[i].button(display_name, key=f"violin_{metric}_btn"):
                                metric_selected = metric
                        
                        # If a metric was selected through buttons, use it as default
                        if metric_selected:
                            distribution_default = metric_selected
                            st.markdown(f"**Selected: {key_metrics_map[metric_selected]}**")
                        else:
                            distribution_default = available_metrics[0] if available_metrics else None
                    else:
                        distribution_default = available_metrics[0] if available_metrics else None
                else:
                    distribution_default = available_metrics[0] if available_metrics else None
                
                # Select metric for distribution plot
                distribution_metric = st.selectbox(
                    "Select metric for distribution analysis",
                    options=available_metrics,
                    index=0 if distribution_default is None else available_metrics.index(distribution_default),
                    key="distribution_metric",
                    help="Choose the metric to visualize distribution across models"
                )
                
                if distribution_metric:
                    try:
                        # Use CV results if available, otherwise use single points
                        cv_results = st.session_state.cv_results if has_cv_results else None
                        fig = plot_violin_distribution(model_results, distribution_metric, cv_results)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating distribution plot: {str(e)}")
        
        # Feature Importance tab
        with viz_tabs[2]:
            st.subheader("Feature Importance Analysis")
            
            # Select model for feature importance
            model_names = list(model_results.keys())
            selected_model = st.selectbox(
                "Select model for feature importance analysis",
                options=model_names,
                index=0
            )
            
            if selected_model:
                try:
                    # Add slider to control the number of features displayed
                    top_n_features = st.slider(
                        "Number of top features to display",
                        min_value=5,
                        max_value=30,
                        value=10,
                        step=1,
                        help="Adjust how many top features are shown in the feature importance chart"
                    )
                    
                    fig = plot_feature_importance(
                        model_results[selected_model]["model"],
                        selected_model,
                        st.session_state.X_train.columns,
                        top_n=top_n_features
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Error generating feature importance for {selected_model}: {str(e)}")
                    st.warning("Feature importance visualization is not available for this model type.")
        
        # Advanced Visualization & Analysis tab
        with viz_tabs[3]:
            st.markdown('<h3 style="font-size: 1.5rem; color: #1E88E5;">Advanced 3D Analysis & Fairness</h3>', unsafe_allow_html=True)
            
            # Initialize advanced visualizer
            advanced_viz = AdvancedVisualizer(model_results)
            
            # Create tabs for different advanced visualizations
            adv_tabs = st.tabs([
                "🌐 3D Performance", 
                "⚖️ Fairness Metrics", 
                "📊 Pareto Frontier", 
                "🔍 SHAP Analysis"
            ])
            
            # 3D Performance Comparison tab
            with adv_tabs[0]:
                st.subheader("3D Performance Visualization")
                st.markdown("This interactive 3D visualization shows the trade-offs between accuracy, execution time, and memory usage.")
                st.markdown("The size of each bubble represents CPU usage, and the color intensity represents model accuracy.")
                
                # Generate 3D scatter plot
                fig = advanced_viz.plot_3d_performance_comparison()
                st.plotly_chart(fig, use_container_width=True, height=700)
                
                # Add radar chart for comprehensive comparison
                st.subheader("Radar Chart Comparison")
                st.markdown("The radar chart below shows how models compare across multiple metrics simultaneously.")
                
                radar_fig = advanced_viz.plot_radar_chart()
                st.plotly_chart(radar_fig, use_container_width=True)
                
            # Fairness Metrics tab
            with adv_tabs[1]:
                st.subheader("Model Fairness Analysis")
                st.markdown("""
                This analysis evaluates models for bias across protected attributes like gender, race, or age.
                Lower values for the metrics below indicate more fair models with less bias.
                """)
                
                # Select protected attribute
                if hasattr(st.session_state, "X_test") and st.session_state.X_test is not None:
                    # Get categorical columns that might be protected attributes
                    potential_protected = st.session_state.categorical_cols
                    
                    if potential_protected:
                        # Allow user to select protected attribute
                        protected_attribute = st.selectbox(
                            "Select protected attribute for fairness analysis",
                            options=potential_protected,
                            help="Choose a categorical feature that represents a protected attribute (e.g., gender, race, age group)"
                        )
                        
                        # Protected attribute name for display
                        protected_name = st.text_input(
                            "Name of the protected attribute", 
                            value=protected_attribute,
                            help="This will be used in metric names"
                        )
                        
                        # Calculate fairness metrics for selected models
                        if st.button("Calculate Fairness Metrics"):
                            if st.session_state.task_type != "classification":
                                st.warning("Fairness metrics are currently only supported for classification tasks.")
                            else:
                                with st.spinner("Calculating fairness metrics..."):
                                    try:
                                        # Calculate fairness metrics for all models
                                        fairness_results = {}
                                        
                                        for model_name, model_data in model_results.items():
                                            # Define protected attributes dictionary
                                            protected_attributes = {protected_attribute: protected_name}
                                            
                                            # Evaluate model fairness
                                            fairness_metrics = evaluate_model_fairness(
                                                model_data["model"],
                                                st.session_state.X_test,
                                                st.session_state.y_test,
                                                protected_attributes
                                            )
                                            
                                            fairness_results[model_name] = fairness_metrics
                                        
                                        # Store in session state
                                        st.session_state.fairness_results = fairness_results
                                        
                                        # Fairness metrics explanation in expandable section
                                        with st.expander("Click to see Fairness Metrics Explanation"):
                                            st.markdown("""
                                            ### Fairness Metrics Explained
                                            
                                            - **Demographic Parity Difference**: Measures the difference in acceptance rates between groups. 
                                              Lower values (closer to 0) indicate more similar treatment across groups (less biased).
                                            
                                            - **Disparate Impact**: The ratio of acceptance rates between groups. 
                                              Values closer to 1 indicate more similar treatment between groups.
                                            
                                            - **Equal Opportunity Difference**: Measures the difference in true positive rates between groups. 
                                              Lower values (closer to 0) indicate more similar true positive rates (less biased).
                                            """)
                                        
                                        # Create enhanced fairness heatmap
                                        st.markdown("### Fairness Metrics Heatmap")
                                        fig = advanced_viz.plot_fairness_heatmap(fairness_results)
                                        st.plotly_chart(fig, use_container_width=True)
                                        
                                        # Show best model for each fairness metric
                                        st.markdown("### Best Models by Fairness")
                                        
                                        # Collect all metrics across all models
                                        all_fairness_metrics = set()
                                        for model_metrics in fairness_results.values():
                                            all_fairness_metrics.update(model_metrics.keys())
                                        
                                        # For each metric, find the best model
                                        metric_cols = st.columns(len(all_fairness_metrics))
                                        for i, metric in enumerate(sorted(all_fairness_metrics)):
                                            # Get best model (lowest value is best for fairness metrics)
                                            best_model = None
                                            best_value = float('inf')
                                            
                                            for model_name, model_metrics in fairness_results.items():
                                                if metric in model_metrics and model_metrics[metric] < best_value:
                                                    best_model = model_name
                                                    best_value = model_metrics[metric]
                                            
                                            if best_model is not None:
                                                # Format metric name for display
                                                display_name = metric.replace("_", " ").title()
                                                
                                                # Create metric card
                                                with metric_cols[i]:
                                                    st.markdown(f"""
                                                    <div style='background-color: #f0f8ff; padding: 10px; border-radius: 5px; border-left: 5px solid #1E88E5;'>
                                                        <div style='font-size: 0.9rem; color: #555;'>{display_name}</div>
                                                        <div style='font-size: 1.4rem; font-weight: bold; color: #1E88E5;'>{best_value:.4f}</div>
                                                        <div style='font-size: 0.8rem;'>Best: {best_model}</div>
                                                    </div>
                                                    """, unsafe_allow_html=True)
                                    except Exception as e:
                                        st.error(f"Error calculating fairness metrics: {str(e)}")
                    else:
                        st.warning("No categorical columns found for fairness analysis. Please ensure your dataset has categorical features that can serve as protected attributes.")
                else:
                    st.warning("Please train models first to enable fairness analysis.")
            
            # Pareto Frontier tab
            with adv_tabs[2]:
                st.subheader("3D Pareto Frontier Analysis")
                st.markdown("""
                This visualization shows the trade-off surface between accuracy, inference time, and memory usage.
                
                - **Red points** are Pareto optimal - no other model is better in all dimensions
                - **Blue points** are dominated by at least one Pareto optimal model
                - The red surface shows the Pareto frontier
                """)
                
                if st.button("Generate 3D Pareto Frontier"):
                    with st.spinner("Calculating and rendering 3D Pareto frontier..."):
                        try:
                            # Create enhanced 3D Pareto frontier
                            fig = advanced_viz.plot_pareto_frontier_3d()
                            st.plotly_chart(fig, use_container_width=True, height=700)
                            
                            # Calculate Pareto frontier data for display
                            pareto_data = pareto_frontier_metrics(model_results)
                            
                            # Store in session state
                            st.session_state.pareto_data = pareto_data
                            
                            # Show Pareto optimal models in a table
                            st.markdown("### Pareto Optimal Models")
                            st.dataframe(pareto_data)
                            
                            # Display insights
                            st.markdown("### Pareto Analysis Insights")
                            
                            # Compare number of Pareto optimal models vs total models
                            pareto_count = len(pareto_data)
                            total_count = len(model_results)
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown(f"""
                                ### Key Statistics
                                - **{pareto_count}** out of **{total_count}** models are Pareto optimal
                                - These models represent the best trade-offs between performance and resources
                                - Models not on the Pareto frontier can be eliminated from consideration
                                """)
                            
                            with col2:
                                st.markdown(f"""
                                ### How to Use This Analysis
                                1. **Identify your constraints** (e.g., memory, speed, accuracy requirements)
                                2. **Narrow down candidates** to Pareto optimal models
                                3. **Choose the model** that best fits your specific needs
                                """)
                            
                            # Recommendations based on priorities
                            st.subheader("Recommendations by Priority")
                            
                            # Columns for different priority scenarios
                            priority_cols = st.columns(3)
                            
                            with priority_cols[0]:
                                st.markdown("#### When Accuracy is Priority")
                                if "Accuracy" in pareto_data.columns:
                                    best_accuracy = pareto_data.loc[pareto_data["Accuracy"].idxmax()]
                                    st.markdown(f"""
                                    <div style='background-color: #f0f8ff; padding: 15px; border-radius: 8px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);'>
                                        <h5 style='color: #1E88E5; margin-top: 0;'>Best Model: {best_accuracy["Model"]}</h5>
                                        <div><strong>Accuracy:</strong> {best_accuracy["Accuracy"]:.4f}</div>
                                        <div><strong>Inference Time:</strong> {best_accuracy["Inference Time"]:.4f}s</div>
                                        <div><strong>Memory:</strong> {best_accuracy["Memory Usage"]:.2f} MB</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            with priority_cols[1]:
                                st.markdown("#### When Speed is Priority")
                                if "Inference Time" in pareto_data.columns:
                                    best_speed = pareto_data.loc[pareto_data["Inference Time"].idxmin()]
                                    st.markdown(f"""
                                    <div style='background-color: #f0f8ff; padding: 15px; border-radius: 8px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);'>
                                        <h5 style='color: #1E88E5; margin-top: 0;'>Best Model: {best_speed["Model"]}</h5>
                                        <div><strong>Accuracy:</strong> {best_speed["Accuracy"]:.4f}</div>
                                        <div><strong>Inference Time:</strong> {best_speed["Inference Time"]:.4f}s</div>
                                        <div><strong>Memory:</strong> {best_speed["Memory Usage"]:.2f} MB</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            with priority_cols[2]:
                                st.markdown("#### When Memory is Priority")
                                if "Memory Usage" in pareto_data.columns:
                                    best_memory = pareto_data.loc[pareto_data["Memory Usage"].idxmin()]
                                    st.markdown(f"""
                                    <div style='background-color: #f0f8ff; padding: 15px; border-radius: 8px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);'>
                                        <h5 style='color: #1E88E5; margin-top: 0;'>Best Model: {best_memory["Model"]}</h5>
                                        <div><strong>Accuracy:</strong> {best_memory["Accuracy"]:.4f}</div>
                                        <div><strong>Inference Time:</strong> {best_memory["Inference Time"]:.4f}s</div>
                                        <div><strong>Memory:</strong> {best_memory["Memory Usage"]:.2f} MB</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                        except Exception as e:
                            st.error(f"Error calculating Pareto frontier: {str(e)}")
            
            # SHAP Analysis tab
            with adv_tabs[3]:
                st.subheader("SHAP Feature Importance Analysis")
                st.markdown("""
                SHAP (SHapley Additive exPlanations) values explain the contribution of each feature to model predictions.
                This analysis helps understand which features are most influential in the model's decisions.
                """)
                
                if not SHAP_AVAILABLE:
                    st.warning("SHAP package is not installed. Please install it using: `pip install shap`")
                else:
                    # Select model for SHAP analysis
                    model_names = list(model_results.keys())
                    selected_model = st.selectbox(
                        "Select model for SHAP analysis",
                        options=model_names,
                        index=0,
                        key="shap_model"
                    )
                    
                    # Sample size for SHAP analysis (to prevent slowdown)
                    sample_size = st.slider(
                        "Sample size for SHAP analysis", 
                        min_value=50, 
                        max_value=500,
                        value=100,
                        step=50,
                        help="Larger samples provide more accurate SHAP values but take longer to calculate"
                    )
                    
                    if st.button("Calculate SHAP Values"):
                        with st.spinner("Calculating SHAP values... This may take a while."):
                            try:
                                # Get model and data
                                model = model_results[selected_model]["model"]
                                
                                # Sample data for SHAP analysis to make it faster
                                if hasattr(st.session_state, "X_train"):
                                    X_sample = st.session_state.X_train.sample(
                                        min(sample_size, len(st.session_state.X_train)), 
                                        random_state=42
                                    )
                                    
                                    # Handle different model types for SHAP calculation
                                    try:
                                        # Try creating an explainer for the model
                                        import shap
                                        
                                        if hasattr(model, "predict_proba"):
                                            # For classifiers, use predict_proba
                                            explainer = shap.Explainer(model)
                                            shap_values = explainer(X_sample)
                                        else:
                                            # For regressors
                                            explainer = shap.Explainer(model)
                                            shap_values = explainer(X_sample)
                                        
                                        # Create enhanced SHAP summary plot
                                        st.subheader(f"Feature Importance for {selected_model}")
                                        fig = advanced_viz.plot_shap_summary(
                                            shap_values.values, 
                                            X_sample.columns.tolist(),
                                            selected_model
                                        )
                                        st.pyplot(fig)
                                        
                                        # Add detailed explanation
                                        st.markdown("""
                                        ### Interpreting SHAP Values
                                        
                                        - The **y-axis** shows features ordered by importance
                                        - The **x-axis** shows SHAP values (feature impact on prediction)
                                        - **Larger absolute values** indicate stronger impact on the model output
                                        - **Positive values** (red) increase the prediction
                                        - **Negative values** (blue) decrease the prediction
                                        """)
                                        
                                    except Exception as e:
                                        st.error(f"Error calculating SHAP values: {str(e)}")
                                        st.markdown(f"""
                                        SHAP analysis may not be supported for this model type.
                                        
                                        Technical error: ```{str(e)}```
                                        """)
                                else:
                                    st.warning("Please train models first to enable SHAP analysis.")
                            except Exception as e:
                                st.error(f"Error in SHAP analysis: {str(e)}")
                
        # Detailed Analysis tab
        with viz_tabs[4]:
            st.subheader("Detailed Model Analysis")
            
            # Select model for detailed analysis
            selected_detail_model = st.selectbox(
                "Select model for detailed analysis",
                options=model_names,
                index=0,
                key="detail_model"
            )
            
            if selected_detail_model:
                model_data = model_results[selected_detail_model]
                
                # Display metrics
                st.write("#### Performance Metrics")
                
                # For classification models, highlight key classification metrics
                if st.session_state.task_type == "classification":
                    # Add section to highlight key classification metrics
                    st.markdown("##### 🎯 Key Classification Metrics")
                    
                    # Define key metrics to display
                    key_metrics = [
                        ("Accuracy", "accuracy_mean", 0.0),
                        ("Precision", "precision_mean", 0.0),
                        ("Recall", "recall_mean", 0.0),
                        ("F1 Score", "f1_mean", 0.0),
                        ("ROC AUC", "roc_auc_mean", 0.0)
                    ]
                    
                    # Create columns for metrics
                    cols = st.columns(len(key_metrics))
                    
                    # Extract metrics from model data
                    metrics_dict = model_data["metrics"].copy()
                    
                    # Display each key metric in its own column with highlighting
                    for i, (display_name, metric_key, _) in enumerate(key_metrics):
                        if metric_key in metrics_dict:
                            metric_value = metrics_dict[metric_key]
                            
                            # Format display for the metric
                            cols[i].markdown(f"""
                            <div style='background-color: #e8f4f8; padding: 10px; border-radius: 5px; border-left: 4px solid #1E88E5; text-align: center;'>
                                <div style='font-size: 1.1rem; font-weight: bold; color: #1E88E5;'>{metric_value:.4f}</div>
                                <div style='font-size: 0.9rem; color: #555;'>{display_name}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                
                # Show all metrics in a table
                st.markdown("##### All Metrics")
                
                # Handle the case when metrics might contain non-numeric values
                metrics_dict = model_data["metrics"].copy()
                metrics_display = pd.DataFrame({
                    "Metric": list(metrics_dict.keys()),
                    "Value": list(metrics_dict.values())
                })
                
                st.dataframe(metrics_display)
                
                # If classification, show confusion matrix
                if st.session_state.task_type == "classification":
                    st.write("#### Confusion Matrix")
                    try:
                        fig = plot_confusion_matrices(
                            model_data["model"],
                            st.session_state.X_test,
                            st.session_state.y_test
                        )
                        st.pyplot(fig)
                    except Exception as e:
                        st.error(f"Error generating confusion matrix: {str(e)}")
                
                # For regression models, show residual plot
                if st.session_state.task_type == "regression":
                    st.write("#### Residual Plot")
                    try:
                        fig = plot_residuals(
                            model_data["model"],
                            st.session_state.X_test,
                            st.session_state.y_test
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating residual plot: {str(e)}")
                
                # Display model parameters
                st.write("#### Model Parameters")
                try:
                    params = model_data["model"].get_params()
                    params_df = pd.DataFrame({
                        "Parameter": list(params.keys()),
                        "Value": [str(v) for v in params.values()]
                    })
                    st.dataframe(params_df)
                except:
                    st.warning("Could not extract model parameters.")
                
                # Download model button
                model_download = model_data["model"]
                
                st.download_button(
                    label="Download Model",
                    data=str(model_download),
                    file_name=f"{selected_detail_model}_model.pkl",
                    mime="application/octet-stream",
                    help="Download the trained model for external use"
                )

# Statistical Analysis page
elif page == "Statistical Analysis":
    st.header("Statistical Analysis")
    
    if not hasattr(st.session_state, "results") or not st.session_state.results:
        st.warning("Please train models first on the 'Model Training' page.")
    else:
        st.subheader("Statistical Tests")
        
        # Select models for statistical comparison
        model_results = st.session_state.results
        model_names = list(model_results.keys())
        
        selected_models = st.multiselect(
            "Select models for statistical comparison",
            options=model_names,
            default=model_names if len(model_names) <= 3 else model_names[:3]
        )
        
        # Select statistical tests
        stat_tests = st.multiselect(
            "Select statistical tests to perform",
            options=["t-test", "Wilcoxon signed-rank test", "Friedman test"],
            default=["t-test"]
        )
        
        # Perform cross-validation
        cv_folds = st.slider("Cross-validation folds", 3, 10, 5)
        
        if st.button("Perform Statistical Analysis"):
            if len(selected_models) < 2:
                st.error("Please select at least two models for comparison.")
            else:
                with st.spinner("Performing statistical analysis..."):
                    try:
                        # Perform cross-validation
                        cv_results = perform_cross_validation(
                            {name: model_results[name]["model"] for name in selected_models},
                            st.session_state.X_train,
                            st.session_state.y_train,
                            cv=cv_folds,
                            task_type=st.session_state.task_type
                        )
                        
                        # Store cv_results in session state for use in violin plots
                        st.session_state.cv_results = cv_results
                        
                        # Display cross-validation results
                        st.subheader("Cross-Validation Results")
                        st.dataframe(cv_results)
                        
                        # Perform statistical tests
                        test_results = perform_statistical_tests(
                            cv_results,
                            selected_models,
                            stat_tests
                        )
                        
                        # Display test results
                        st.subheader("Statistical Test Results")
                        
                        for test_name, test_result in test_results.items():
                            st.write(f"#### {test_name} Results")
                            st.dataframe(test_result)
                            
                            # Interpretation
                            st.write("Interpretation:")
                            if test_name == "t-test" or test_name == "Wilcoxon signed-rank test":
                                for i, row in test_result.iterrows():
                                    if row["p-value"] < 0.05:
                                        st.write(f"• There is a statistically significant difference between {row['Model 1']} and {row['Model 2']} (p-value: {row['p-value']:.4f}).")
                                    else:
                                        st.write(f"• There is no statistically significant difference between {row['Model 1']} and {row['Model 2']} (p-value: {row['p-value']:.4f}).")
                            elif test_name == "Friedman test":
                                if test_result.loc[0, "p-value"] < 0.05:
                                    st.write(f"• There is a statistically significant difference among the models (p-value: {test_result.loc[0, 'p-value']:.4f}).")
                                else:
                                    st.write(f"• There is no statistically significant difference among the models (p-value: {test_result.loc[0, 'p-value']:.4f}).")
                        
                        # AI-Generated Insights
                        st.subheader("🧠 AI-Generated Insights")
                        st.markdown("""
                        Based on the statistical analysis and dataset characteristics, here are some AI-generated insights
                        to help interpret the results and guide your model selection.
                        """)
                        
                        # Generate insights only if we have dataset_profile
                        if hasattr(st.session_state, "dataset_profile") and st.session_state.dataset_profile:
                            with st.spinner("Generating AI insights..."):
                                try:
                                    # Get metrics used
                                    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
                                    
                                    # Generate insights based on model results and dataset profile
                                    insights = generate_ai_insights(
                                        st.session_state.dataset_profile,
                                        model_results,
                                        metrics
                                    )
                                    
                                    # Store in session state
                                    st.session_state.ai_insights = insights
                                    
                                    # Display insights
                                    st.markdown(f"""
                                    <div style="padding: 1.5rem; background-color: #f8f9fa; border-radius: 0.5rem; margin-bottom: 1rem;">
                                        {insights}
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                                    # Integrate with model recommender if available
                                    if hasattr(st.session_state, "dataset_profile"):
                                        st.markdown("### Model Recommendations Based on Analysis")
                                        
                                        if st.button("Get Model Recommendations from Analysis"):
                                            with st.spinner("Generating model recommendations..."):
                                                # Create model recommender
                                                recommender = ModelRecommender()
                                                
                                                # Get recommendations
                                                recommendations = recommender.recommend_models(
                                                    st.session_state.dataset_profile, 
                                                    top_n=3
                                                )
                                                
                                                # Store in session state
                                                st.session_state.model_recommendations = recommendations
                                                
                                                # Match with actual results
                                                enhanced_recommendations = match_results_with_recommendations(
                                                    model_results,
                                                    recommendations
                                                )
                                                
                                                # Store enhanced recommendations
                                                st.session_state.enhanced_recommendations = enhanced_recommendations
                                                
                                                # Display recommendation vs actual performance
                                                st.markdown("#### Recommended vs. Actual Performance")
                                                
                                                # Create a comparison table
                                                comparison_data = {
                                                    "Model": [],
                                                    "Recommendation Score": [],
                                                    "Actual Performance": [],
                                                    "Match?": []
                                                }
                                                
                                                for model_name, data in enhanced_recommendations.items():
                                                    if "actual_performance" in data and "recommendation_score" in data:
                                                        comparison_data["Model"].append(model_name)
                                                        comparison_data["Recommendation Score"].append(data["recommendation_score"])
                                                        comparison_data["Actual Performance"].append(data["actual_performance"])
                                                        comparison_data["Match?"].append("✓" if data["recommendation_score"] == data["actual_rank"] else "✗")
                                                
                                                # Display comparison
                                                st.dataframe(pd.DataFrame(comparison_data))
                                                
                                                # Link to full recommendations
                                                st.markdown("""
                                                For complete recommendations and detailed explanations, visit the 
                                                [Model Recommender](#model-recommender) page.
                                                """)
                                        else:
                                            st.info("Click the button above to generate model recommendations based on your dataset characteristics and statistical analysis results.")
                                except Exception as e:
                                    st.warning(f"Error generating AI insights: {str(e)}")
                                    st.info("To get AI-powered model recommendations, please first analyze your dataset in the 'Model Recommender' page.")
                        else:
                            # No dataset profile available
                            st.info("To get more detailed insights and model recommendations, please train models with a complete dataset profile.")
                    except Exception as e:
                        st.error(f"Error performing statistical analysis: {str(e)}")

# Model Recommender page
elif page == "Model Recommender":
    st.header("🧠 Model Recommender")
    
    st.markdown("""
    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem; margin-bottom: 1rem;">
        <h4 style="margin-top: 0;">AI-Powered Model Recommendations</h4>
        <p>This tool analyzes your dataset characteristics and recommends the most suitable machine learning models 
        based on statistical properties, feature relationships, and data complexity.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.data is None:
        st.warning("Please upload data first on the 'Data Upload' page.")
    elif not hasattr(st.session_state, "target") or st.session_state.target is None:
        st.warning("Please select a target variable first on the 'Data Preprocessing' page.")
    else:
        # Prepare data for analysis
        X = st.session_state.data[st.session_state.feature_cols] if hasattr(st.session_state, "feature_cols") else st.session_state.data.drop(columns=[st.session_state.target])
        y = st.session_state.data[st.session_state.target]
        task_type = st.session_state.task_type if hasattr(st.session_state, "task_type") else ("classification" if y.dtype == "object" or y.dtype == "category" or y.nunique() < 10 else "regression")
        categorical_features = st.session_state.categorical_cols if hasattr(st.session_state, "categorical_cols") else []
        
        # Dataset overview tab
        tab1, tab2 = st.tabs(["Dataset Analysis", "Model Recommendations"])
        
        with tab1:
            st.subheader("Dataset Characteristics")
            
            # Generate dataset overview
            dataset_overview = get_dataset_overview(X, y, task_type, categorical_features)
            st.markdown(dataset_overview)
            
            # Analysis button
            if st.button("Analyze Dataset Characteristics"):
                with st.spinner("Analyzing dataset characteristics..."):
                    # Create model recommender instance
                    recommender = ModelRecommender()
                    
                    # Analyze dataset
                    try:
                        dataset_profile = recommender.analyze_dataset(X, y, task_type, categorical_features)
                        st.session_state.dataset_profile = dataset_profile
                        
                        # Display dataset characteristics
                        st.subheader("Advanced Dataset Analysis")
                        
                        # Basic stats
                        st.markdown("### 📊 Basic Statistics")
                        basic_stats = dataset_profile["characteristics"]["basic_stats"]
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Sample Count", basic_stats["n_samples"])
                            st.metric("Feature Count", basic_stats["n_features"])
                        
                        with col2:
                            st.metric("Categorical Features", basic_stats["n_categorical_features"])
                            st.metric("Numerical Features", basic_stats["n_numerical_features"])
                        
                        with col3:
                            # Different metrics based on task type
                            if task_type == "classification":
                                if "n_classes" in basic_stats:
                                    st.metric("Number of Classes", basic_stats["n_classes"])
                                if "is_highly_imbalanced" in basic_stats and basic_stats["is_highly_imbalanced"]:
                                    st.warning("⚠️ Dataset is highly imbalanced")
                                elif "is_moderately_imbalanced" in basic_stats and basic_stats["is_moderately_imbalanced"]:
                                    st.info("ℹ️ Dataset is moderately imbalanced")
                            else:
                                if "target_is_skewed" in basic_stats and basic_stats["target_is_skewed"]:
                                    st.warning("⚠️ Target distribution is skewed")
                        
                        # Feature relationships
                        st.markdown("### 🔗 Feature Relationships")
                        feature_rels = dataset_profile["characteristics"]["feature_relationships"]
                        
                        if "relationship_analysis_skipped" in feature_rels:
                            st.info(feature_rels["relationship_analysis_skipped"])
                        else:
                            col1, col2 = st.columns(2)
                            with col1:
                                if "mean_feature_correlation" in feature_rels:
                                    corr_level = feature_rels.get("feature_correlation_level", "medium")
                                    corr_color = {
                                        "high": "red",
                                        "medium": "orange",
                                        "low": "green"
                                    }.get(corr_level, "blue")
                                    
                                    st.markdown(f"""
                                    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                        <h5 style="margin-top: 0;">Feature Correlation</h5>
                                        <p>Mean correlation: <span style="color: {corr_color}; font-weight: bold;">
                                        {feature_rels["mean_feature_correlation"]:.2f}</span></p>
                                        <p>Level: <span style="color: {corr_color}; font-weight: bold;">
                                        {corr_level.title()}</span></p>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            with col2:
                                if "high_correlation_pairs_count" in feature_rels:
                                    st.metric("Highly Correlated Feature Pairs", feature_rels["high_correlation_pairs_count"])
                                    
                                if "has_dominant_features" in feature_rels:
                                    if feature_rels["has_dominant_features"]:
                                        st.warning("⚠️ Dataset has dominant features")
                                    else:
                                        st.success("✅ Feature importance is well distributed")
                            
                            # Top features by mutual information
                            if "top_features_by_mi" in feature_rels:
                                st.markdown("#### Top Features by Mutual Information")
                                st.write(", ".join(feature_rels["top_features_by_mi"]))
                        
                        # Data quality
                        st.markdown("### 🧹 Data Quality")
                        data_quality = dataset_profile["characteristics"]["data_quality"]
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            # Missing values
                            missing_level = data_quality.get("missing_value_level", "none")
                            missing_color = {
                                "high": "red",
                                "medium": "orange",
                                "low": "green",
                                "none": "green"
                            }.get(missing_level, "blue")
                            
                            st.markdown(f"""
                            <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                <h5 style="margin-top: 0;">Missing Values</h5>
                                <p>Count: {data_quality.get("total_missing_values", 0)}</p>
                                <p>Rate: <span style="color: {missing_color}; font-weight: bold;">
                                {data_quality.get("missing_rate", 0):.2%}</span></p>
                                <p>Level: <span style="color: {missing_color}; font-weight: bold;">
                                {missing_level.title()}</span></p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            # Outliers
                            if "outlier_level" in data_quality:
                                outlier_level = data_quality["outlier_level"]
                                outlier_color = {
                                    "high": "red",
                                    "medium": "orange",
                                    "low": "green"
                                }.get(outlier_level, "blue")
                                
                                st.markdown(f"""
                                <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                    <h5 style="margin-top: 0;">Outliers</h5>
                                    <p>Count: {data_quality.get("potential_outliers_count", 0)}</p>
                                    <p>Rate: <span style="color: {outlier_color}; font-weight: bold;">
                                    {data_quality.get("outlier_rate", 0):.2%}</span></p>
                                    <p>Level: <span style="color: {outlier_color}; font-weight: bold;">
                                    {outlier_level.title()}</span></p>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # Data complexity
                        st.markdown("### 🔄 Data Complexity")
                        complexity = dataset_profile["characteristics"]["complexity"]
                        
                        if "complexity_analysis_skipped" in complexity:
                            st.info(complexity["complexity_analysis_skipped"])
                        else:
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Categorical complexity
                                if "categorical_complexity" in complexity:
                                    cat_level = complexity["categorical_complexity"]
                                    cat_color = {
                                        "high": "red",
                                        "medium": "orange",
                                        "low": "green"
                                    }.get(cat_level, "blue")
                                    
                                    st.markdown(f"""
                                    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                        <h5 style="margin-top: 0;">Categorical Complexity</h5>
                                        <p>Mean Entropy: {complexity.get("mean_categorical_entropy", 0):.2f}</p>
                                        <p>Level: <span style="color: {cat_color}; font-weight: bold;">
                                        {cat_level.title()}</span></p>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            with col2:
                                # Feature non-linearity
                                if "feature_nonlinearity" in complexity:
                                    nonlin_level = complexity["feature_nonlinearity"]
                                    nonlin_color = {
                                        "high": "red",
                                        "medium": "orange",
                                        "low": "green"
                                    }.get(nonlin_level, "blue")
                                    
                                    st.markdown(f"""
                                    <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                        <h5 style="margin-top: 0;">Feature Non-linearity</h5>
                                        <p>Mean Skewness: {complexity.get("mean_feature_skewness", 0):.2f}</p>
                                        <p>Level: <span style="color: {nonlin_color}; font-weight: bold;">
                                        {nonlin_level.title()}</span></p>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            # Class separation (for classification only)
                            if task_type == "classification" and "class_separation" in complexity:
                                sep_level = complexity["class_separation"]
                                sep_color = {
                                    "high": "green",
                                    "medium": "orange",
                                    "low": "red"
                                }.get(sep_level, "blue")
                                
                                st.markdown(f"""
                                <div style="padding: 1rem; background-color: #f8f9fa; border-radius: 0.5rem;">
                                    <h5 style="margin-top: 0;">Class Separation</h5>
                                    <p>Mean Distance: {complexity.get("mean_class_separation", 0):.2f}</p>
                                    <p>Level: <span style="color: {sep_color}; font-weight: bold;">
                                    {sep_level.title()}</span></p>
                                    <p><i>Higher separation means classes are more easily distinguishable</i></p>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.error(f"Error analyzing dataset: {str(e)}")
        
        with tab2:
            st.subheader("Model Recommendations")
            
            if not hasattr(st.session_state, "dataset_profile"):
                st.info("Please analyze your dataset first in the 'Dataset Analysis' tab.")
            else:
                # UI for recommendation options
                st.markdown("### Recommendation Options")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    top_n = st.slider("Number of recommendations", 1, 10, 3)
                
                with col2:
                    priority = st.selectbox(
                        "Prioritize",
                        options=["accuracy", "speed", "interpretability", "memory", None],
                        format_func=lambda x: "Balanced" if x is None else x.capitalize(),
                        index=4
                    )
                
                # Add option to compare with trained models
                compare_results = st.checkbox("Compare with trained model results", value=True,
                                         help="Enable to see how recommended models performed on your dataset")
                
                # Generate recommendations
                if st.button("Get Model Recommendations"):
                    with st.spinner("Generating model recommendations..."):
                        try:
                            # Create model recommender instance
                            recommender = ModelRecommender()
                            
                            # Get recommendations
                            recommendations = recommender.recommend_models(
                                st.session_state.dataset_profile, 
                                top_n=top_n,
                                prioritize=priority
                            )
                            
                            # Store recommendations in session state
                            st.session_state.model_recommendations = recommendations
                            
                            # If user has trained models, match recommendations with actual results
                            if compare_results and hasattr(st.session_state, "results") and st.session_state.results:
                                try:
                                    # Match recommendations with actual performance
                                    enhanced_recommendations = match_results_with_recommendations(
                                        st.session_state.results,
                                        recommendations
                                    )
                                    st.session_state.enhanced_recommendations = enhanced_recommendations
                                    
                                    # Generate AI insights if we have results
                                    with st.spinner("Generating AI insights based on dataset characteristics and model performance..."):
                                        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
                                        insights = generate_ai_insights(
                                            st.session_state.dataset_profile,
                                            st.session_state.results,
                                            metrics
                                        )
                                        st.session_state.ai_insights = insights
                                except Exception as e:
                                    st.warning(f"Could not compare with model results: {str(e)}")
                            
                            # Display recommendations
                            st.markdown("## Top Recommended Models")
                            
                            # Display each recommendation as a card
                            for i, rec in enumerate(recommendations):
                                model_name = rec["model"]
                                score = rec["score"]
                                profile = rec["profile"]
                                reasons = rec["reasons"]
                                
                                # Create medal based on position
                                medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
                                
                                st.markdown(f"""
                                <div style="padding: 1.5rem; background-color: #f8f9fa; border-radius: 0.5rem; margin-bottom: 1rem; border-left: 5px solid #1E88E5;">
                                    <h3 style="margin-top: 0;">{medal} {model_name} <span style="color: #1E88E5; float: right;">Score: {score:.1f}</span></h3>
                                    <hr>
                                    <div style="display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1rem;">
                                        <div style="flex: 1; min-width: 120px;">
                                            <strong>Training Speed</strong><br>
                                            {profile['training_speed'].title()}
                                        </div>
                                        <div style="flex: 1; min-width: 120px;">
                                            <strong>Inference Speed</strong><br>
                                            {profile['inference_speed'].title()}
                                        </div>
                                        <div style="flex: 1; min-width: 120px;">
                                            <strong>Interpretability</strong><br>
                                            {profile['interpretability'].title()}
                                        </div>
                                        <div style="flex: 1; min-width: 120px;">
                                            <strong>Handles Categorical</strong><br>
                                            {'Yes' if profile['handles_categorical'] else 'No'}
                                        </div>
                                        <div style="flex: 1; min-width: 120px;">
                                            <strong>Handles Missing Values</strong><br>
                                            {'Yes' if profile['handles_missing_values'] else 'No'}
                                        </div>
                                    </div>
                                    
                                    <div style="display: flex; flex-wrap: wrap; gap: 1rem;">
                                        <div style="flex: 1; min-width: 250px;">
                                            <h5>Strengths</h5>
                                            <ul style="margin-top: 0.5rem;">
                                                {"".join([f"<li>{strength}</li>" for strength in profile["strengths"]])}
                                            </ul>
                                        </div>
                                        <div style="flex: 1; min-width: 250px;">
                                            <h5>Weaknesses</h5>
                                            <ul style="margin-top: 0.5rem;">
                                                {"".join([f"<li>{weakness}</li>" for weakness in profile["weaknesses"]])}
                                            </ul>
                                        </div>
                                    </div>
                                    
                                    <h5>Why This Model Is Recommended</h5>
                                    <ul style="margin-top: 0.5rem;">
                                        {"".join([f"<li>{reason}</li>" for reason in reasons])}
                                    </ul>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Display overall comparison
                            st.markdown("## Model Comparison")
                            
                            # Create comparison metrics
                            comparison_data = {
                                "Model": [],
                                "Score": [],
                                "Training Speed": [],
                                "Inference Speed": [],
                                "Interpretability": [],
                                "Handles Categorical": [],
                                "Handles Missing Values": []
                            }
                            
                            for rec in recommendations:
                                comparison_data["Model"].append(rec["model"])
                                comparison_data["Score"].append(rec["score"])
                                comparison_data["Training Speed"].append(rec["profile"]["training_speed"].title())
                                comparison_data["Inference Speed"].append(rec["profile"]["inference_speed"].title())
                                comparison_data["Interpretability"].append(rec["profile"]["interpretability"].title())
                                comparison_data["Handles Categorical"].append("Yes" if rec["profile"]["handles_categorical"] else "No")
                                comparison_data["Handles Missing Values"].append("Yes" if rec["profile"]["handles_missing_values"] else "No")
                            
                            # Create comparison dataframe
                            comparison_df = pd.DataFrame(comparison_data)
                            st.dataframe(comparison_df)
                            
                            # Display enhanced recommendations if available
                            if hasattr(st.session_state, "enhanced_recommendations") and st.session_state.enhanced_recommendations:
                                st.markdown("## 🔄 Recommendations vs. Actual Performance")
                                st.markdown("""
                                This section compares the theoretical recommendations with actual performance
                                from your trained models. Use this to validate the recommendation quality.
                                """)
                                
                                enhanced_recs = st.session_state.enhanced_recommendations
                                
                                # Create a dataframe for comparison
                                comparison_columns = ["Model", "Recommendation Score", "Actual Rank", "Predicted Performance", "Actual Performance"]
                                enhanced_data = []
                                
                                for model_name, data in enhanced_recs.items():
                                    if "actual_performance" in data and "predicted_performance" in data:
                                        enhanced_data.append([
                                            model_name,
                                            data.get("recommendation_score", "N/A"),
                                            data.get("actual_rank", "N/A"),
                                            data.get("predicted_performance", "N/A"),
                                            data.get("actual_performance", "N/A")
                                        ])
                                
                                if enhanced_data:
                                    enhanced_df = pd.DataFrame(enhanced_data, columns=comparison_columns)
                                    st.dataframe(enhanced_df)
                                    
                                    # No recommendation accuracy display - removed as requested
                            
                            # AI-generated insights section removed as requested
                            
                            # Provide guidance on how to use the recommendations
                            st.markdown("## How to Use These Recommendations")
                            st.markdown("""
                            1. Go to the **Model Selection** page and select the recommended models
                            2. Train the models and compare their performance
                            3. Consider the tradeoffs between accuracy, speed, interpretability, and other factors
                            4. Choose the model that best fits your specific requirements
                            
                            Remember that these recommendations are based on statistical analysis of your dataset
                            and theoretical model properties. Actual performance may vary.
                            """)
                        
                        except Exception as e:
                            st.error(f"Error generating model recommendations: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center">
        <p>TabularBench - A Comprehensive Model Benchmarking Tool for Tabular Data | Developed using Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
