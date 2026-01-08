# TabularBench - Model Benchmarking Tool

A comprehensive machine learning benchmarking and analysis tool built with Streamlit. TabularBench enables you to compare multiple ML models, evaluate their performance, analyze fairness metrics, and get AI-powered recommendations for your tabular datasets.

## Features

### 🎯 Core Functionality
- **Multi-Model Comparison**: Benchmark multiple machine learning models simultaneously
- **Classification & Regression**: Support for both classification and regression tasks
- **Automated Preprocessing**: Intelligent data preprocessing with customizable options
- **Comprehensive Metrics**: Extensive evaluation metrics for model performance
- **Fairness Analysis**: Built-in fairness metrics to evaluate model bias
- **Model Recommendations**: AI-powered model recommendations based on dataset characteristics

### 📊 Supported Models

**Classification:**
- Random Forest
- XGBoost
- Gradient Boosting
- Logistic Regression
- SVM (Support Vector Machine)
- LightGBM (if available)
- CatBoost (if available)

**Regression:**
- Random Forest
- XGBoost
- Gradient Boosting
- Linear Regression
- Ridge Regression
- Lasso Regression
- SVM (Support Vector Regression)
- LightGBM (if available)
- CatBoost (if available)

### 📈 Evaluation Metrics

**Classification:**
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Log Loss
- Matthews Correlation Coefficient

**Regression:**
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)
- R² Score
- Explained Variance

### 🔍 Advanced Features
- **Statistical Analysis**: Perform statistical tests and cross-validation
- **Feature Importance**: Visualize feature importance using SHAP (if available)
- **Resource Monitoring**: Track training time and memory usage
- **Interactive Visualizations**: Comprehensive plots and charts for model comparison
- **Fairness Metrics**: Evaluate model fairness across protected attributes
- **Model Recommender**: Get personalized model recommendations based on your dataset

## Installation

### Prerequisites
- Python 3.11 or higher
- pip or uv package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd MysterySquad
```

2. Install dependencies using one of the following methods:

**Using uv (recommended):**
```bash
uv sync
```

**Using pip:**
```bash
pip install -r requirements.txt
```

**Note:** The project uses `pyproject.toml` for dependency management. If using pip, you may need to install dependencies manually:
```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly xgboost catboost lightgbm
```

3. Install optional dependencies for enhanced features:
```bash
pip install shap psutil
```

## Usage

### Running the Application

Start the Streamlit application:
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Workflow

1. **Upload Dataset**: Upload your CSV file or use one of the sample datasets
2. **Configure Task**: Select whether it's a classification or regression task
3. **Select Target Variable**: Choose the column you want to predict
4. **Preprocessing Options**: Configure data preprocessing settings
5. **Select Models**: Choose which models to benchmark
6. **Train & Evaluate**: Run the benchmarking process
7. **Analyze Results**: Explore metrics, visualizations, and recommendations

### Sample Datasets

The project includes sample datasets in the `sample_data/` directory:
- `breast_cancer_dataset.csv`
- `diabetes_dataset.csv`
- `iris_dataset.csv`
- `wine_dataset.csv`

## Project Structure

```
MysterySquad/
├── app.py                      # Main Streamlit application
├── models.py                   # Model definitions and training functions
├── preprocessing.py            # Data preprocessing utilities
├── metrics.py                  # Evaluation metrics
├── fairness_metrics.py         # Fairness evaluation metrics
├── visualization.py            # Basic visualization functions
├── advanced_visualizations.py # Advanced visualization features
├── statistical_analysis.py     # Statistical tests and analysis
├── model_recommender.py        # AI model recommendation engine
├── utils.py                    # Utility functions
├── sample_data.py              # Sample data loading utilities
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project configuration
├── uv.lock                     # Dependency lock file
└── sample_data/                # Sample datasets
    ├── breast_cancer_dataset.csv
    ├── diabetes_dataset.csv
    ├── iris_dataset.csv
    └── wine_dataset.csv
```

## Key Modules

### `models.py`
Contains model definitions, default parameters, and training functions for all supported ML models.

### `preprocessing.py`
Handles data preprocessing including:
- Missing value imputation
- Outlier removal (IQR method)
- Categorical encoding (One-Hot, Label)
- Feature scaling (StandardScaler, MinMaxScaler)

### `metrics.py`
Implements comprehensive evaluation metrics and resource monitoring (training time, memory usage).

### `fairness_metrics.py`
Calculates fairness metrics including:
- Demographic parity
- Equalized odds
- Equal opportunity
- Pareto frontier analysis

### `model_recommender.py`
AI-powered model recommendation system that analyzes dataset characteristics and suggests optimal models.

### `statistical_analysis.py`
Performs statistical tests, cross-validation, and generates AI-powered insights.

## Configuration

### Preprocessing Options
- **Handle Missing Values**: Automatically impute missing values
- **Remove Outliers**: Remove outliers using IQR method
- **Encoding Method**: Choose between One-Hot Encoding or Label Encoding
- **Feature Scaling**: StandardScaler, MinMaxScaler, or None

### Model Parameters
Each model comes with sensible defaults, but you can customize:
- Tree depth
- Number of estimators
- Learning rate
- Regularization parameters
- And more...

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Add your license here]

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Uses [scikit-learn](https://scikit-learn.org/) for machine learning models
- Visualization powered by [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/), and [Plotly](https://plotly.com/)

## Support

For issues, questions, or contributions, please open an issue on the repository.

---

**Note**: This project is actively maintained. Make sure to keep your dependencies up to date for the best experience.

