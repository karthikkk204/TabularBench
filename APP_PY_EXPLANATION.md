# Complete Explanation of app.py

## 📋 Table of Contents
1. [File Overview](#file-overview)
2. [Imports & Setup](#imports--setup)
3. [Page Configuration](#page-configuration)
4. [Session State Management](#session-state-management)
5. [UI Components](#ui-components)
6. [Page-by-Page Breakdown](#page-by-page-breakdown)
7. [Key Patterns & Functions](#key-patterns--functions)

---

## File Overview

**app.py** is the main Streamlit application file (~2400 lines). It's the **frontend layer** that:
- Creates the user interface
- Handles user interactions
- Displays results and visualizations
- Manages data flow between pages
- Integrates with backend modules

---

## Imports & Setup

### Lines 1-30: Core Imports

```python
import streamlit as st          # Main UI framework
import pandas as pd             # Data manipulation
import numpy as np              # Numerical operations
import os, tempfile, time        # File handling & utilities
import matplotlib.pyplot as plt    # Plotting

# Backend module imports
from models import ...           # ML model functions
from metrics import ...          # Evaluation metrics
from visualization import ...    # Plotting functions
from preprocessing import ...   # Data cleaning
from statistical_analysis import ...  # Statistical tests
from fairness_metrics import ...      # Bias analysis
from model_recommender import ...     # AI recommendations
```

**What this means:** You're importing all the backend functionality that other team members built. You use these functions to:
- Train models
- Evaluate performance
- Create visualizations
- Process data

---

## Page Configuration

### Lines 32-38: Streamlit Page Setup

```python
st.set_page_config(
    page_title="TabularBench - Model Benchmarking Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)
```

**Purpose:**
- Sets browser tab title
- Adds favicon (📊 emoji)
- Uses wide layout (more horizontal space)
- Sidebar starts expanded

---

## Custom CSS Styling

### Lines 40-132: Custom CSS

This section defines all your custom styling using HTML/CSS embedded in Streamlit.

**Key Style Classes:**

1. **`.main-header`** (Lines 43-48)
   - Large blue title (#1E88E5)
   - Font size: 2.5rem
   - Bold (700 weight)

2. **`.metric-card`** (Lines 79-84)
   - Light gray background (#f0f2f6)
   - Rounded corners
   - Padding for spacing

3. **`.progress-step`** (Lines 94-100)
   - Shows workflow progress
   - Blue left border (#1E88E5)
   - Used for step indicators

4. **`.step-number`** (Lines 109-119)
   - Circular badge for step numbers
   - Blue background
   - White text, centered

**How to use:** These classes are applied via `st.markdown()` with `unsafe_allow_html=True`

---

## Session State Management

### Lines 134-160: Session State Initialization

**What is Session State?**
- Streamlit's way to store data between page interactions
- Persists as user navigates between pages
- Resets when app restarts

**Key Variables Stored:**

```python
st.session_state.data = None              # Uploaded dataset
st.session_state.models = {}              # Trained models
st.session_state.results = {}             # Evaluation results
st.session_state.target = None             # Target variable name
st.session_state.feature_cols = []        # Selected features
st.session_state.categorical_cols = []     # Categorical columns
st.session_state.numerical_cols = []       # Numerical columns
st.session_state.task_type = None         # "classification" or "regression"
st.session_state.X_train = ...            # Training data
st.session_state.X_test = ...              # Test data
st.session_state.y_train = ...            # Training labels
st.session_state.y_test = ...             # Test labels
```

**Why this matters:** Without session state, data would be lost every time the page refreshes or user navigates.

---

## UI Components

### Lines 162-256: Metric Explanations & Tooltips

**Purpose:** Provides help text for metrics users might not understand.

**Structure:**
- Dictionary mapping metric names to explanations
- Helper function `metric_tooltip()` creates HTML tooltips
- Used throughout the app to add ℹ️ icons with explanations

**Example Usage:**
```python
metric_explanations = {
    "Accuracy": "The proportion of correctly classified instances...",
    "Precision": "The ratio of correctly predicted positive observations...",
    # ... more metrics
}
```

---

## Main UI Structure

### Lines 258-344: Header & Navigation

**1. Page Title (Lines 259-260)**
```python
st.markdown('<h1 class="main-header">TabularBench</h1>', unsafe_allow_html=True)
```
- Displays main title using custom CSS class

**2. Sidebar Navigation (Lines 280-285)**
```python
with st.sidebar:
    page = st.radio(
        "Select a page",
        ["Data Upload", "Data Preprocessing", "Model Selection", ...]
    )
```
- Creates radio buttons for page selection
- User clicks to navigate between pages

**3. Progress Tracker (Lines 287-344)**
- Shows which step user is on
- Visual indicators: ✓ (completed), number (current), gray (future)
- Uses columns to display all steps horizontally

---

## Page-by-Page Breakdown

### 📤 Page 1: Data Upload (Lines 347-443)

**Purpose:** Let users upload their dataset or select a sample dataset.

**Key Components:**

1. **File Uploader (Lines 353-357)**
```python
uploaded_file = st.file_uploader(
    "Upload your dataset (CSV, Excel, or JSON)",
    type=["csv", "xlsx", "xls", "json"]
)
```
- Streamlit widget for file upload
- Accepts multiple file types

2. **File Processing (Lines 359-382)**
```python
# Save to temporary file
with tempfile.NamedTemporaryFile(...) as tmp_file:
    tmp_file.write(uploaded_file.getvalue())
    tmp_filepath = tmp_file.name

# Load data using backend function
df = load_data(tmp_filepath)  # From utils.py

# Store in session state
st.session_state.data = df

# Detect data types (backend function)
categorical_cols, numerical_cols = detect_data_types(df)
```
- Saves uploaded file temporarily
- Calls `load_data()` from `utils.py` (Data Engineer's code)
- Calls `detect_data_types()` from `preprocessing.py`
- Stores everything in session state

3. **Sample Datasets (Lines 397-421)**
- Dropdown to select sample dataset
- Button to load it
- Pre-loaded datasets for testing

4. **Data Preview (Lines 423-442)**
- Shows first 10 rows with `st.dataframe()`
- Displays data shape (rows × columns)
- Lists categorical and numerical columns
- Shows basic statistics

---

### 🔧 Page 2: Data Preprocessing (Lines 444-591)

**Purpose:** Configure how data should be cleaned and prepared.

**Key Sections:**

1. **Target Variable Selection (Lines 452-506)**
```python
target_col = st.selectbox(
    "Select the target variable",
    options=st.session_state.data.columns.tolist()
)
```
- Dropdown to choose what to predict
- Automatically detects if classification or regression
- Shows target variable statistics

2. **Feature Selection (Lines 508-519)**
```python
selected_features = st.multiselect(
    "Select features to include",
    options=all_features,
    default=all_features
)
```
- Multi-select widget
- User chooses which columns to use as features

3. **Preprocessing Options (Lines 521-543)**
```python
preprocessing_options = {
    "handle_missing": st.checkbox("Handle missing values", value=True),
    "remove_outliers": st.checkbox("Remove outliers", value=False),
    "encode_method": st.radio("Categorical encoding", ["One-Hot", "Label", "None"]),
    "feature_scaling": st.radio("Feature scaling", ["StandardScaler", "MinMaxScaler", "None"])
}
```
- Checkboxes and radio buttons for options
- Stored in dictionary

4. **Train-Test Split (Lines 545-548)**
```python
test_size = st.slider("Test set size (%)", 10, 50, 20, 5) / 100
random_state = st.number_input("Random state", 0, 999, 42, 1)
```
- Slider for test size percentage
- Number input for random seed

5. **Preprocessing Execution (Lines 551-590)**
```python
if st.button("Preprocess Data"):
    # Extract features and target
    X = st.session_state.data[st.session_state.feature_cols]
    y = st.session_state.data[st.session_state.target]
    
    # Call backend preprocessing function
    X_processed = preprocess_data(
        X, 
        categorical_cols=...,
        numerical_cols=...,
        options=preprocessing_options
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(...)
    
    # Store in session state
    st.session_state.X_train = X_train
    st.session_state.X_test = X_test
    # ... etc
```
- Button triggers preprocessing
- Calls `preprocess_data()` from `preprocessing.py` (Data Engineer's code)
- Splits data into train/test
- Stores everything in session state

---

### 🤖 Page 3: Model Selection (Lines 592-687)

**Purpose:** Let users choose which ML models to train and configure their parameters.

**Key Components:**

1. **Get Available Models (Line 602)**
```python
available_models = get_available_models(st.session_state.task_type)
```
- Calls backend function to get models for classification or regression
- Returns dictionary: `{"Random Forest": RandomForestClassifier, ...}`

2. **Model Grouping (Lines 608-611)**
- Groups models by library (scikit-learn, XGBoost, etc.)
- Displays in organized columns

3. **Model Selection Checkboxes (Lines 618-641)**
```python
for model_name in sklearn_models:
    if model_name in available_models:
        model_selections[model_name] = {}
        model_selections[model_name]["selected"] = st.checkbox(
            f"• {model_name}", 
            value=True,  # Default checked
            key=f"select_{model_name}"
        )
```
- Creates checkbox for each model
- User can select multiple models

4. **Hyperparameter Configuration (Lines 643-676)**
```python
with st.expander(f"{model_name} Configuration"):
    default_params = get_default_params(model_name, task_type)
    
    for param_name, param_value in default_params.items():
        if isinstance(param_value, int):
            model_params[param_name] = st.number_input(param_name, value=param_value)
        elif isinstance(param_value, float):
            model_params[param_name] = st.number_input(param_name, value=param_value, format="%.4f")
        # ... more types
```
- Expandable section for each selected model
- Gets default parameters from backend
- Creates input widgets based on parameter type
- User can customize hyperparameters

5. **Save Selections (Lines 679-686)**
```python
if st.button("Save Model Selections"):
    st.session_state.model_selections = model_selections
    # Validation and success message
```
- Stores selected models and parameters in session state

---

### 🚀 Page 4: Model Training (Lines 688-792)

**Purpose:** Train selected models and evaluate their performance.

**Key Flow:**

1. **Metric Selection (Lines 699-709)**
```python
available_metrics = get_available_metrics(st.session_state.task_type)
selected_metrics = st.multiselect(
    "Choose metrics for evaluation",
    options=list(available_metrics.keys()),
    default=list(available_metrics.keys())[0:3]
)
```
- Gets available metrics from backend
- User selects which metrics to calculate

2. **Training Loop (Lines 712-767)**
```python
if st.button("Train Models"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, (model_name, model_config) in enumerate(selected_models.items()):
        status_text.text(f"Training {model_name}...")
        
        # Train model (backend function)
        model = train_model(
            model_name, 
            model_config["params"], 
            X_train, 
            y_train,
            task_type
        )
        
        # Evaluate model (backend function)
        metrics_results = evaluate_model(
            model, 
            X_test, 
            y_test,
            selected_metrics,
            task_type
        )
        
        # Store results
        training_results[model_name] = {
            "model": model,
            "metrics": metrics_results,
            "training_time": training_time
        }
        
        # Update progress
        progress_bar.progress((i + 1) / total_models)
```
- Progress bar shows training progress
- Status text updates for each model
- Calls `train_model()` from `models.py` (ML Engineer's code)
- Calls `evaluate_model()` from `metrics.py` (ML Engineer's code)
- Stores results in dictionary

3. **Results Display (Lines 775-791)**
```python
# Create results dataframe
results_data = []
for model_name, result in training_results.items():
    model_result = {"Model": model_name}
    model_result.update(result["metrics"])
    model_result["Training Time"] = format_time(result["training_time"])
    results_data.append(model_result)

results_df = pd.DataFrame(results_data)
st.dataframe(results_df)
```
- Converts results to DataFrame
- Displays in table format

---

### 📊 Page 5: Results & Visualization (Lines 793-1779)

**Purpose:** Display comprehensive visualizations and analysis of trained models.

**Structure:** Uses tabs to organize different visualization types.

#### Tab 1: Model Overview (Lines 810-1057)

**Key Features:**

1. **Metric Cards (Lines 860-896)**
```python
# Find best model by accuracy
best_accuracy_model = results_df.loc[results_df["Accuracy"].idxmax()]
with metric_cols[0]:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Best Accuracy</div>
        <div class="metric-value">{best_accuracy_model["Accuracy"]:.4f}</div>
        <div>{best_accuracy_model["Model"]}</div>
    </div>
    """, unsafe_allow_html=True)
```
- Highlights best performing models
- Uses custom CSS classes for styling

2. **Model Comparison Chart (Lines 900-918)**
```python
comparison_metric = st.selectbox("Select metric for comparison", ...)
fig = plot_model_comparison(model_results, comparison_metric)
st.plotly_chart(fig, use_container_width=True)
```
- User selects metric to compare
- Calls `plot_model_comparison()` from `visualization.py` (Analytics Specialist's code)
- Displays interactive Plotly chart

3. **Detailed Metrics Table (Lines 920-1056)**
- Shows all metrics in table format
- Special handling for cross-validation metrics (mean ± std)
- Resource usage metrics (time, memory, CPU)
- Tooltips for metric explanations

#### Tab 2: Advanced Visualizations (Lines 1058-1293)

**Sub-tabs:**

1. **Metric-wise Comparison (Lines 1082-1156)**
```python
selected_metrics = st.multiselect("Select metrics to compare", ...)
fig = plot_metric_comparison_bars(model_results, selected_metrics)
st.plotly_chart(fig, use_container_width=True)
```
- User selects multiple metrics
- Bar chart comparing all models

2. **Performance Heatmap (Lines 1158-1204)**
```python
fig = plot_performance_heatmap(model_results, heatmap_metrics)
st.plotly_chart(fig, use_container_width=True)
```
- Color-coded heatmap of all metrics
- Easy to spot best models

3. **Resource vs. Performance (Lines 1206-1225)**
```python
fig = plot_resource_performance(model_results, resource_metric)
st.plotly_chart(fig, use_container_width=True)
```
- Scatter plot: performance vs. resource usage
- Helps find efficient models

4. **Metric Distribution (Lines 1227-1292)**
```python
fig = plot_violin_distribution(model_results, distribution_metric, cv_results)
st.plotly_chart(fig, use_container_width=True)
```
- Violin plots showing distribution
- Uses cross-validation results if available

#### Tab 3: Feature Importance (Lines 1294-1328)

```python
selected_model = st.selectbox("Select model", ...)
top_n_features = st.slider("Number of top features", 5, 30, 10)

fig = plot_feature_importance(
    model_results[selected_model]["model"],
    selected_model,
    X_train.columns,
    top_n=top_n_features
)
st.plotly_chart(fig, use_container_width=True)
```
- User selects model
- Slider to control how many features to show
- Bar chart of feature importance

#### Tab 4: Fairness & Pareto Analysis (Lines 1329-1665)

**Sub-sections:**

1. **3D Performance (Lines 1344-1359)**
```python
advanced_viz = AdvancedVisualizer(model_results)
fig = advanced_viz.plot_3d_performance_comparison()
st.plotly_chart(fig, use_container_width=True, height=700)
```
- 3D scatter plot
- Shows accuracy, time, memory in 3D space

2. **Fairness Metrics (Lines 1361-1475)**
```python
protected_attribute = st.selectbox("Select protected attribute", ...)

if st.button("Calculate Fairness Metrics"):
    fairness_metrics = evaluate_model_fairness(
        model_data["model"],
        X_test,
        y_test,
        protected_attributes
    )
    # Display results
```
- User selects protected attribute (e.g., gender, race)
- Calls `evaluate_model_fairness()` from `fairness_metrics.py`
- Shows fairness heatmap

3. **Pareto Frontier (Lines 1476-1575)**
```python
if st.button("Generate 3D Pareto Frontier"):
    fig = advanced_viz.plot_pareto_frontier_3d()
    st.plotly_chart(fig, use_container_width=True, height=700)
    
    pareto_data = pareto_frontier_metrics(model_results)
    st.dataframe(pareto_data)
```
- Shows optimal models (Pareto optimal)
- Models that can't be improved in all dimensions

4. **SHAP Analysis (Lines 1577-1664)**
```python
if SHAP_AVAILABLE:
    sample_size = st.slider("Sample size", 50, 500, 100)
    
    if st.button("Calculate SHAP Values"):
        explainer = shap.Explainer(model)
        shap_values = explainer(X_sample)
        fig = advanced_viz.plot_shap_summary(...)
        st.pyplot(fig)
```
- Explains model predictions
- Shows feature contributions
- Only works if SHAP is installed

#### Tab 5: Model Details (Lines 1666-1779)

```python
selected_detail_model = st.selectbox("Select model", ...)
model_data = model_results[selected_detail_model]

# Display all metrics
st.dataframe(metrics_display)

# Confusion matrix (classification)
if task_type == "classification":
    fig = plot_confusion_matrices(...)
    st.pyplot(fig)

# Residual plot (regression)
if task_type == "regression":
    fig = plot_residuals(...)
    st.plotly_chart(fig)

# Model parameters
params = model_data["model"].get_params()
st.dataframe(params_df)

# Download button
st.download_button("Download Model", ...)
```
- Detailed view of single model
- All metrics, confusion matrix, parameters
- Option to download model

---

### 📈 Page 6: Statistical Analysis (Lines 1780-1953)

**Purpose:** Perform statistical tests to compare models.

**Key Flow:**

1. **Model Selection (Lines 1793-1797)**
```python
selected_models = st.multiselect(
    "Select models for statistical comparison",
    options=model_names,
    default=model_names[:3]
)
```

2. **Test Selection (Lines 1799-1804)**
```python
stat_tests = st.multiselect(
    "Select statistical tests",
    options=["t-test", "Wilcoxon signed-rank test", "Friedman test"],
    default=["t-test"]
)
```

3. **Cross-Validation (Lines 1806-1825)**
```python
cv_folds = st.slider("Cross-validation folds", 3, 10, 5)

cv_results = perform_cross_validation(
    {name: model_results[name]["model"] for name in selected_models},
    X_train,
    y_train,
    cv=cv_folds,
    task_type=task_type
)
```
- Calls `perform_cross_validation()` from `statistical_analysis.py`
- Stores results for violin plots

4. **Statistical Tests (Lines 1831-1857)**
```python
test_results = perform_statistical_tests(
    cv_results,
    selected_models,
    stat_tests
)

# Display results with interpretation
for test_name, test_result in test_results.items():
    st.dataframe(test_result)
    # Interpret p-values
```
- Calls `perform_statistical_tests()` from `statistical_analysis.py`
- Shows p-values and significance

5. **AI Insights (Lines 1859-1950)**
```python
insights = generate_ai_insights(
    dataset_profile,
    model_results,
    metrics
)
st.markdown(insights)
```
- Calls `generate_ai_insights()` from `statistical_analysis.py`
- Displays AI-generated recommendations

---

### 🧠 Page 7: Model Recommender (Lines 1954-2385)

**Purpose:** Get AI-powered model recommendations based on dataset characteristics.

**Structure:** Two tabs

#### Tab 1: Dataset Analysis (Lines 1980-2183)

1. **Dataset Overview (Lines 1983-1985)**
```python
dataset_overview = get_dataset_overview(X, y, task_type, categorical_features)
st.markdown(dataset_overview)
```
- Calls backend function for overview

2. **Analyze Dataset (Lines 1988-2183)**
```python
if st.button("Analyze Dataset Characteristics"):
    recommender = ModelRecommender()
    dataset_profile = recommender.analyze_dataset(X, y, task_type, categorical_features)
    st.session_state.dataset_profile = dataset_profile
    
    # Display characteristics
    basic_stats = dataset_profile["characteristics"]["basic_stats"]
    st.metric("Sample Count", basic_stats["n_samples"])
    # ... more metrics
```
- Creates `ModelRecommender` instance
- Calls `analyze_dataset()` method
- Displays comprehensive dataset analysis:
  - Basic statistics
  - Feature relationships
  - Data quality
  - Complexity metrics

#### Tab 2: Model Recommendations (Lines 2185-2384)

1. **Recommendation Options (Lines 2192-2209)**
```python
top_n = st.slider("Number of recommendations", 1, 10, 3)
priority = st.selectbox("Prioritize", ["accuracy", "speed", "interpretability", ...])
compare_results = st.checkbox("Compare with trained model results")
```

2. **Generate Recommendations (Lines 2212-2250)**
```python
if st.button("Get Model Recommendations"):
    recommender = ModelRecommender()
    recommendations = recommender.recommend_models(
        dataset_profile, 
        top_n=top_n,
        prioritize=priority
    )
    st.session_state.model_recommendations = recommendations
```
- Calls `recommend_models()` method
- Returns list of recommended models with scores and reasons

3. **Display Recommendations (Lines 2251-2310)**
```python
for i, rec in enumerate(recommendations):
    model_name = rec["model"]
    score = rec["score"]
    reasons = rec["reasons"]
    
    # Create styled card
    st.markdown(f"""
    <div style="padding: 1.5rem; background-color: #f8f9fa; ...">
        <h3>{medal} {model_name} <span>Score: {score:.1f}</span></h3>
        <h5>Why This Model Is Recommended</h5>
        <ul>
            {"".join([f"<li>{reason}</li>" for reason in reasons])}
        </ul>
    </div>
    """, unsafe_allow_html=True)
```
- Displays each recommendation as styled card
- Shows score, strengths, weaknesses, reasons

4. **Comparison Table (Lines 2312-2337)**
```python
comparison_df = pd.DataFrame(comparison_data)
st.dataframe(comparison_df)
```
- Side-by-side comparison of recommended models

---

## Key Patterns & Functions

### Pattern 1: Page Navigation

```python
if page == "Page Name":
    # Page content
elif page == "Another Page":
    # Another page content
```

**Why:** Streamlit reruns entire script on interaction. Using `if/elif` ensures only current page's code runs.

### Pattern 2: Session State Checks

```python
if st.session_state.data is None:
    st.warning("Please upload data first.")
else:
    # Proceed with page content
```

**Why:** Prevents errors when user skips steps. Always check prerequisites.

### Pattern 3: Progress Indicators

```python
with st.spinner("Processing..."):
    # Long-running operation
    result = some_function()

progress_bar = st.progress(0)
for i, item in enumerate(items):
    process(item)
    progress_bar.progress((i + 1) / len(items))
```

**Why:** Shows user that something is happening. Prevents confusion during long operations.

### Pattern 4: Error Handling

```python
try:
    result = risky_operation()
    st.success("Operation completed!")
except Exception as e:
    st.error(f"Error: {str(e)}")
```

**Why:** Gracefully handles errors. Shows helpful messages instead of crashing.

### Pattern 5: Conditional Display

```python
if st.session_state.task_type == "classification":
    # Show classification-specific content
else:
    # Show regression-specific content
```

**Why:** Different tasks need different UI elements and metrics.

### Pattern 6: Column Layouts

```python
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Metric 1", value1)
with col2:
    st.metric("Metric 2", value2)
with col3:
    st.metric("Metric 3", value3)
```

**Why:** Organizes content horizontally. Better use of screen space.

### Pattern 7: Expanders

```python
with st.expander("Click to see details"):
    st.markdown("Detailed information here...")
```

**Why:** Hides detailed content by default. Keeps UI clean.

---

## Data Flow Summary

```
User Uploads Data
    ↓
[Data Upload Page]
    ↓
Data stored in st.session_state.data
    ↓
[Data Preprocessing Page]
    ↓
User configures preprocessing
    ↓
Calls preprocess_data() → Returns cleaned data
    ↓
Data split → Stored in session state
    ↓
[Model Selection Page]
    ↓
User selects models & parameters
    ↓
Stored in st.session_state.model_selections
    ↓
[Model Training Page]
    ↓
For each selected model:
    - Calls train_model() → Returns trained model
    - Calls evaluate_model() → Returns metrics
    ↓
Results stored in st.session_state.results
    ↓
[Results & Visualization Page]
    ↓
Calls visualization functions → Returns Plotly figures
    ↓
Displays charts using st.plotly_chart()
```

---

## Important Notes for Frontend Development

### 1. **Always Check Prerequisites**
Before displaying any page content, check if required data exists:
```python
if st.session_state.data is None:
    st.warning("Please upload data first.")
    return  # or use else clause
```

### 2. **Use Session State for Persistence**
Don't use regular variables for data that needs to persist:
```python
# ❌ Wrong
data = load_data(file)

# ✅ Correct
st.session_state.data = load_data(file)
```

### 3. **Handle Loading States**
Show spinners or progress bars for long operations:
```python
with st.spinner("Training models..."):
    train_models()
```

### 4. **Provide User Feedback**
Always show success/error messages:
```python
st.success("Data loaded successfully!")
st.error("Error loading data: {error}")
st.warning("This may take a while...")
st.info("Tip: Try different models for better results")
```

### 5. **Use Appropriate Widgets**
- `st.selectbox()` - Single choice from list
- `st.multiselect()` - Multiple choices
- `st.slider()` - Numeric range
- `st.checkbox()` - Boolean option
- `st.radio()` - Single choice from small set
- `st.text_input()` - Text entry

### 6. **Organize with Tabs**
For complex pages, use tabs:
```python
tab1, tab2, tab3 = st.tabs(["Tab 1", "Tab 2", "Tab 3"])
with tab1:
    # Content for tab 1
```

### 7. **Custom Styling**
Use `st.markdown()` with HTML for custom styling:
```python
st.markdown("""
<div style="background-color: #f0f0f0; padding: 10px;">
    Custom styled content
</div>
""", unsafe_allow_html=True)
```

---

## Common Issues & Solutions

### Issue 1: Data Lost on Navigation
**Solution:** Always use `st.session_state` instead of regular variables.

### Issue 2: Page Shows Old Data
**Solution:** Clear session state or add refresh button.

### Issue 3: Slow Loading
**Solution:** Use `@st.cache_data` decorator on expensive operations (though this is backend concern).

### Issue 4: Widgets Reset
**Solution:** Use `key` parameter to maintain widget state:
```python
st.selectbox("Choose option", options, key="my_selectbox")
```

### Issue 5: Layout Issues
**Solution:** Use `st.columns()` for horizontal layout, containers for grouping.

---

## Quick Reference: Key Functions You Call

| Function | Module | Purpose |
|----------|--------|---------|
| `load_data()` | `utils.py` | Load CSV/Excel/JSON files |
| `detect_data_types()` | `preprocessing.py` | Identify categorical/numerical columns |
| `preprocess_data()` | `preprocessing.py` | Clean and transform data |
| `get_available_models()` | `models.py` | Get list of models for task type |
| `get_default_params()` | `models.py` | Get default hyperparameters |
| `train_model()` | `models.py` | Train a model |
| `evaluate_model()` | `metrics.py` | Calculate performance metrics |
| `get_available_metrics()` | `metrics.py` | Get metrics for task type |
| `plot_model_comparison()` | `visualization.py` | Create comparison chart |
| `plot_feature_importance()` | `visualization.py` | Feature importance chart |
| `perform_cross_validation()` | `statistical_analysis.py` | Run cross-validation |
| `evaluate_model_fairness()` | `fairness_metrics.py` | Calculate fairness metrics |
| `ModelRecommender()` | `model_recommender.py` | AI model recommendation |

---

This is your complete guide to understanding `app.py`! 🎉

