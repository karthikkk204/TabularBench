"""
Model recommendation engine based on dataset characteristics.
This module analyzes dataset properties and suggests optimal models.
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import scipy

class ModelRecommender:
    """Recommends machine learning models based on dataset characteristics."""
    
    def __init__(self):
        """Initialize the recommender with model profiles and rules."""
        # Model characteristics and strengths
        self.model_profiles = {
            # Tree-based models
            "RandomForest": {
                "handles_categorical": True,
                "handles_missing_values": False,
                "handles_imbalanced": True,
                "training_speed": "medium",
                "inference_speed": "medium",
                "interpretability": "medium",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "medium",
                "strengths": [
                    "Handles non-linear relationships well",
                    "Robust to outliers",
                    "Good for feature importance analysis",
                    "Rarely overfits with proper tuning"
                ],
                "weaknesses": [
                    "Black box (harder to interpret than single trees)",
                    "Slower than linear models",
                    "May struggle with very sparse high-dimensional data"
                ]
            },
            "GradientBoosting": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": True,
                "training_speed": "slow",
                "inference_speed": "medium",
                "interpretability": "low",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "medium",
                "strengths": [
                    "Usually best-in-class accuracy for tabular data",
                    "Handles non-linear relationships well",
                    "Customizable loss functions"
                ],
                "weaknesses": [
                    "Prone to overfitting without careful tuning",
                    "Slow to train (especially for large datasets)",
                    "Less interpretable than linear models or single trees"
                ]
            },
            "XGBoost": {
                "handles_categorical": False,
                "handles_missing_values": True,
                "handles_imbalanced": True,
                "training_speed": "medium",
                "inference_speed": "fast",
                "interpretability": "low",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "large",
                "strengths": [
                    "Often wins Kaggle competitions for tabular data",
                    "Highly optimized implementation",
                    "Can handle missing values natively",
                    "Good built-in regularization options"
                ],
                "weaknesses": [
                    "More hyperparameters to tune",
                    "Less interpretable than simpler models",
                    "Can overfit on small datasets"
                ]
            },
            "LightGBM": {
                "handles_categorical": True,
                "handles_missing_values": True,
                "handles_imbalanced": True,
                "training_speed": "fast",
                "inference_speed": "fast",
                "interpretability": "low",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "large",
                "strengths": [
                    "Faster training than XGBoost or standard GBM",
                    "Good memory efficiency",
                    "Handles categorical features natively",
                    "Excellent for large datasets"
                ],
                "weaknesses": [
                    "May be less accurate on small datasets",
                    "Requires careful tuning to prevent overfitting",
                    "Less common in production environments"
                ]
            },
            "CatBoost": {
                "handles_categorical": True,
                "handles_missing_values": True,
                "handles_imbalanced": True,
                "training_speed": "medium",
                "inference_speed": "fast",
                "interpretability": "low",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "medium",
                "strengths": [
                    "Excels with categorical features",
                    "Less need for extensive preprocessing",
                    "Good out-of-the-box performance",
                    "Reduces overfitting with ordered boosting"
                ],
                "weaknesses": [
                    "Slower training than LightGBM",
                    "Newer library with potentially fewer resources",
                    "Less interpretable than simpler models"
                ]
            },
            # Linear models
            "LogisticRegression": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": False,
                "training_speed": "fast",
                "inference_speed": "very fast",
                "interpretability": "high",
                "handles_high_dim": False,
                "noise_robust": False,
                "data_size_preference": "any",
                "strengths": [
                    "Highly interpretable coefficients",
                    "Very fast training and inference",
                    "Works well for linearly separable data",
                    "Good baseline model",
                    "Built-in regularization options (L1, L2)"
                ],
                "weaknesses": [
                    "Cannot capture non-linear relationships",
                    "Assumes feature independence",
                    "Sensitive to outliers",
                    "May underperform for complex datasets"
                ]
            },
            "LinearRegression": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": "N/A",  # Not applicable for regression
                "training_speed": "very fast",
                "inference_speed": "very fast",
                "interpretability": "high",
                "handles_high_dim": False,
                "noise_robust": False,
                "data_size_preference": "any",
                "strengths": [
                    "Excellent interpretability",
                    "Fast training and prediction",
                    "Statistical inference capabilities",
                    "Simple baseline model"
                ],
                "weaknesses": [
                    "Cannot model non-linear relationships",
                    "Sensitive to outliers",
                    "Assumes normal distribution of errors",
                    "Assumes feature independence"
                ]
            },
            "Ridge": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": "N/A",  # Not applicable for regression
                "training_speed": "fast",
                "inference_speed": "very fast",
                "interpretability": "high",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "any",
                "strengths": [
                    "L2 regularization reduces overfitting",
                    "Works well with many features",
                    "High interpretability",
                    "Good for correlated features"
                ],
                "weaknesses": [
                    "Cannot model non-linear relationships",
                    "Still somewhat sensitive to outliers",
                    "All features remain in the model"
                ]
            },
            "Lasso": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": "N/A",  # Not applicable for regression
                "training_speed": "fast",
                "inference_speed": "very fast",
                "interpretability": "high",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "any",
                "strengths": [
                    "L1 regularization for feature selection",
                    "Reduces model complexity",
                    "High interpretability",
                    "Good for high-dimensional sparse data"
                ],
                "weaknesses": [
                    "Cannot model non-linear relationships",
                    "Unstable with highly correlated features",
                    "May remove too many features"
                ]
            },
            # Other models
            "SVM": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": False,
                "training_speed": "slow",
                "inference_speed": "medium",
                "interpretability": "low",
                "handles_high_dim": True,
                "noise_robust": True,
                "data_size_preference": "small",
                "strengths": [
                    "Works well in high-dimensional spaces",
                    "Effective with clear margin of separation",
                    "Versatile with different kernel functions",
                    "Memory efficient (uses support vectors)"
                ],
                "weaknesses": [
                    "Slow training for large datasets",
                    "Difficult to interpret",
                    "Sensitive to kernel choice and parameters",
                    "Poor performance with overlapping classes"
                ]
            },
            "KNN": {
                "handles_categorical": False,
                "handles_missing_values": False,
                "handles_imbalanced": False,
                "training_speed": "very fast",
                "inference_speed": "very slow",
                "interpretability": "medium",
                "handles_high_dim": False,
                "noise_robust": False,
                "data_size_preference": "small",
                "strengths": [
                    "Simple to understand and implement",
                    "No training phase (lazy learner)",
                    "Naturally handles multi-class problems",
                    "Non-parametric (no assumptions about data)"
                ],
                "weaknesses": [
                    "Slow inference with large datasets",
                    "Curse of dimensionality",
                    "Sensitive to feature scaling",
                    "Memory-intensive (stores all training data)"
                ]
            },
            "DecisionTree": {
                "handles_categorical": True,
                "handles_missing_values": False,
                "handles_imbalanced": False,
                "training_speed": "fast",
                "inference_speed": "very fast",
                "interpretability": "high",
                "handles_high_dim": False,
                "noise_robust": False,
                "data_size_preference": "medium",
                "strengths": [
                    "Highly interpretable decision rules",
                    "Handles non-linear relationships",
                    "Feature importance rankings",
                    "No assumptions about data distribution"
                ],
                "weaknesses": [
                    "Prone to overfitting",
                    "Unstable (high variance)",
                    "May create biased trees with imbalanced classes",
                    "Poor performance with small datasets"
                ]
            },
            "NaiveBayes": {
                "handles_categorical": True,
                "handles_missing_values": False,
                "handles_imbalanced": True,
                "training_speed": "very fast",
                "inference_speed": "very fast",
                "interpretability": "medium",
                "handles_high_dim": True,
                "noise_robust": False,
                "data_size_preference": "any",
                "strengths": [
                    "Very fast training and inference",
                    "Works well with high-dimensional data (e.g., text)",
                    "Effective with small training sets",
                    "Good for multi-class problems"
                ],
                "weaknesses": [
                    "Assumes feature independence (naive assumption)",
                    "Sensitive to feature redundancy",
                    "Doesn't handle feature interactions",
                    "Sub-optimal with continuous numerical features"
                ]
            }
        }
        
        # Initialize dataset characteristic analyzers
        self.analyzers = {
            "basic_stats": self._analyze_basic_stats,
            "feature_relationships": self._analyze_feature_relationships,
            "data_quality": self._analyze_data_quality,
            "complexity": self._analyze_data_complexity
        }
    
    def analyze_dataset(self, X, y, task_type, categorical_features=None):
        """
        Analyze dataset characteristics and return a comprehensive dataset profile.
        
        Parameters
        ----------
        X : DataFrame
            Feature dataframe
        y : Series
            Target variable
        task_type : str
            Either 'classification' or 'regression'
        categorical_features : list, optional
            List of categorical column names
            
        Returns
        -------
        dict
            Dataset characteristics profile
        """
        dataset_profile = {
            "task_type": task_type,
            "characteristics": {}
        }
        
        # Get categorical features if not provided
        if categorical_features is None:
            categorical_features = []
            for col in X.columns:
                if X[col].dtype == 'object' or X[col].dtype == 'category':
                    categorical_features.append(col)
        
        dataset_profile["categorical_features"] = categorical_features
        
        # Apply all analyzers
        for analyzer_name, analyzer_func in self.analyzers.items():
            dataset_profile["characteristics"].update(
                analyzer_func(X, y, task_type, categorical_features)
            )
        
        return dataset_profile
    
    def _analyze_basic_stats(self, X, y, task_type, categorical_features):
        """Basic dataset statistics."""
        stats = {}
        
        # Dataset size
        n_samples, n_features = X.shape
        stats["n_samples"] = n_samples
        stats["n_features"] = n_features
        stats["n_categorical_features"] = len(categorical_features)
        stats["n_numerical_features"] = n_features - len(categorical_features)
        
        # Feature/sample ratio
        stats["feature_to_sample_ratio"] = n_features / n_samples if n_samples > 0 else float('inf')
        
        # Class distribution (for classification)
        if task_type == 'classification':
            class_counts = y.value_counts()
            stats["n_classes"] = len(class_counts)
            
            # Class imbalance ratio (majority:minority)
            if len(class_counts) > 1:
                stats["class_imbalance_ratio"] = class_counts.max() / class_counts.min()
                
                # Imbalance assessment
                if stats["class_imbalance_ratio"] > 10:
                    stats["is_highly_imbalanced"] = True
                elif stats["class_imbalance_ratio"] > 3:
                    stats["is_moderately_imbalanced"] = True
                else:
                    stats["is_balanced"] = True
            
            # Binary or multiclass
            if len(class_counts) == 2:
                stats["classification_type"] = "binary"
            else:
                stats["classification_type"] = "multiclass"
        
        # Target distribution (for regression)
        if task_type == 'regression':
            stats["target_min"] = float(y.min())
            stats["target_max"] = float(y.max())
            stats["target_mean"] = float(y.mean())
            stats["target_median"] = float(y.median())
            # Use scipy.stats for skewness calculation
            stats["target_skew"] = float(scipy.stats.skew(y))
            
            # Check if target is skewed
            if abs(stats["target_skew"]) > 1:
                stats["target_is_skewed"] = True
        
        # High-dimensional check
        if stats["feature_to_sample_ratio"] > 0.1:
            stats["is_high_dimensional"] = True
        
        # Sample size assessment
        if n_samples < 100:
            stats["sample_size_category"] = "very_small"
        elif n_samples < 1000:
            stats["sample_size_category"] = "small"
        elif n_samples < 10000:
            stats["sample_size_category"] = "medium"
        elif n_samples < 100000:
            stats["sample_size_category"] = "large"
        else:
            stats["sample_size_category"] = "very_large"
            
        return {"basic_stats": stats}
    
    def _analyze_feature_relationships(self, X, y, task_type, categorical_features):
        """Analyze relationships between features."""
        stats = {}
        
        # Only compute for datasets with reasonable number of features to avoid computational issues
        if X.shape[1] > 100 or X.shape[0] > 10000:
            stats["relationship_analysis_skipped"] = "Dataset too large for detailed correlation analysis"
            return {"feature_relationships": stats}
        
        try:
            # Get numerical features
            numerical_features = [col for col in X.columns if col not in categorical_features]
            
            if len(numerical_features) > 1:
                # Correlation analysis for numerical features
                X_num = X[numerical_features]
                
                # Drop columns with zero variance
                X_num = X_num.loc[:, X_num.var() > 0]
                
                if X_num.shape[1] > 1:
                    # Calculate correlation matrix
                    corr_matrix = X_num.corr().abs()
                    
                    # Get the mean of the absolute correlations
                    mean_correlation = corr_matrix.sum().sum() / (corr_matrix.shape[0] * corr_matrix.shape[1])
                    stats["mean_feature_correlation"] = float(mean_correlation)
                    
                    # Count highly correlated features (|corr| > 0.8)
                    high_corr = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                    high_corr_count = (high_corr > 0.8).sum().sum()
                    stats["high_correlation_pairs_count"] = int(high_corr_count)
                    
                    # Correlation assessment
                    if mean_correlation > 0.5:
                        stats["feature_correlation_level"] = "high"
                    elif mean_correlation > 0.2:
                        stats["feature_correlation_level"] = "medium"
                    else:
                        stats["feature_correlation_level"] = "low"
            
            # Feature importance/relevance using mutual information
            if task_type == 'classification':
                mutual_info = []
                for col in X.columns:
                    feature = X[col].values.reshape(-1, 1)
                    
                    # Skip columns with missing values
                    if np.isnan(feature).any():
                        continue
                    
                    # Convert categorical features to numeric if needed
                    if col in categorical_features:
                        try:
                            feature = pd.factorize(feature.ravel())[0].reshape(-1, 1)
                        except:
                            continue
                    
                    try:
                        mi = mutual_info_classif(feature, y, random_state=42)[0]
                        mutual_info.append((col, mi))
                    except:
                        continue
                
                if mutual_info:
                    # Sort by mutual information
                    mutual_info.sort(key=lambda x: x[1], reverse=True)
                    
                    # Get top 5 most important features
                    stats["top_features_by_mi"] = [f[0] for f in mutual_info[:5]]
                    
                    # Calculate mean MI
                    mean_mi = np.mean([mi for _, mi in mutual_info])
                    stats["mean_mutual_information"] = float(mean_mi)
                    
                    # Check if some features are much more important than others
                    if mutual_info and len(mutual_info) > 1:
                        top_mi = mutual_info[0][1]
                        avg_rest = np.mean([mi for _, mi in mutual_info[1:]])
                        
                        if top_mi > 5 * avg_rest:
                            stats["has_dominant_features"] = True
                        else:
                            stats["has_dominant_features"] = False
            
            elif task_type == 'regression':
                # Similar analysis for regression
                mutual_info = []
                for col in X.columns:
                    feature = X[col].values.reshape(-1, 1)
                    
                    # Skip columns with missing values
                    if np.isnan(feature).any():
                        continue
                    
                    # Convert categorical features to numeric if needed
                    if col in categorical_features:
                        try:
                            feature = pd.factorize(feature.ravel())[0].reshape(-1, 1)
                        except:
                            continue
                    
                    try:
                        mi = mutual_info_regression(feature, y, random_state=42)[0]
                        mutual_info.append((col, mi))
                    except:
                        continue
                
                if mutual_info:
                    # Sort by mutual information
                    mutual_info.sort(key=lambda x: x[1], reverse=True)
                    
                    # Get top 5 most important features
                    stats["top_features_by_mi"] = [f[0] for f in mutual_info[:5]]
                    
                    # Calculate mean MI
                    mean_mi = np.mean([mi for _, mi in mutual_info])
                    stats["mean_mutual_information"] = float(mean_mi)
        
        except Exception as e:
            stats["error"] = f"Error in correlation analysis: {str(e)}"
        
        return {"feature_relationships": stats}
    
    def _analyze_data_quality(self, X, y, task_type, categorical_features):
        """Analyze data quality issues like missing values and outliers."""
        stats = {}
        
        # Missing values analysis
        missing_counts = X.isnull().sum()
        total_missing = missing_counts.sum()
        
        stats["total_missing_values"] = int(total_missing)
        stats["missing_rate"] = float(total_missing / (X.shape[0] * X.shape[1]))
        
        # Feature-wise missing value rates
        if total_missing > 0:
            missing_features = missing_counts[missing_counts > 0]
            stats["features_with_missing"] = len(missing_features)
            
            # Features with high missing rate (>30%)
            high_missing = missing_features[missing_features / X.shape[0] > 0.3]
            stats["features_high_missing_rate"] = len(high_missing)
            
            # Missing value assessment
            if stats["missing_rate"] > 0.2:
                stats["missing_value_level"] = "high"
            elif stats["missing_rate"] > 0.05:
                stats["missing_value_level"] = "medium"
            else:
                stats["missing_value_level"] = "low"
        else:
            stats["missing_value_level"] = "none"
        
        # Outlier analysis for numerical features
        try:
            numerical_features = [col for col in X.columns if col not in categorical_features]
            
            if numerical_features:
                X_num = X[numerical_features]
                
                # Count potential outliers using IQR method
                outlier_counts = 0
                for col in X_num.columns:
                    q1 = X_num[col].quantile(0.25)
                    q3 = X_num[col].quantile(0.75)
                    iqr = q3 - q1
                    
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    
                    outliers = X_num[(X_num[col] < lower_bound) | (X_num[col] > upper_bound)][col]
                    outlier_counts += len(outliers)
                
                stats["potential_outliers_count"] = int(outlier_counts)
                stats["outlier_rate"] = float(outlier_counts / (X.shape[0] * len(numerical_features)))
                
                # Outlier assessment
                if stats["outlier_rate"] > 0.1:
                    stats["outlier_level"] = "high"
                elif stats["outlier_rate"] > 0.01:
                    stats["outlier_level"] = "medium"
                else:
                    stats["outlier_level"] = "low"
        except Exception as e:
            stats["outlier_analysis_error"] = f"Error in outlier analysis: {str(e)}"
        
        return {"data_quality": stats}
    
    def _analyze_data_complexity(self, X, y, task_type, categorical_features):
        """Analyze dataset complexity."""
        stats = {}
        
        # Skip for very large datasets to avoid computational issues
        if X.shape[0] > 10000 or X.shape[1] > 100:
            stats["complexity_analysis_skipped"] = "Dataset too large for detailed complexity analysis"
            return {"complexity": stats}
        
        try:
            # Feature entropy (for categorical features)
            if categorical_features:
                entropy_values = []
                for col in categorical_features:
                    # Skip if column contains missing values
                    if X[col].isnull().any():
                        continue
                    
                    # Calculate entropy
                    counts = X[col].value_counts(normalize=True)
                    entropy = -np.sum(counts * np.log2(counts))
                    entropy_values.append(entropy)
                
                if entropy_values:
                    stats["mean_categorical_entropy"] = float(np.mean(entropy_values))
                    
                    # Entropy assessment
                    if stats["mean_categorical_entropy"] > 3:
                        stats["categorical_complexity"] = "high"
                    elif stats["mean_categorical_entropy"] > 1.5:
                        stats["categorical_complexity"] = "medium"
                    else:
                        stats["categorical_complexity"] = "low"
            
            # Numerical feature complexity
            numerical_features = [col for col in X.columns if col not in categorical_features]
            
            if numerical_features:
                X_num = X[numerical_features].select_dtypes(include=np.number)
                
                if not X_num.empty:
                    # Check for non-linearity using skewness
                    skewness = X_num.skew()
                    mean_skewness = abs(skewness.mean())
                    stats["mean_feature_skewness"] = float(mean_skewness)
                    
                    # Non-linearity assessment based on skewness
                    if mean_skewness > 1:
                        stats["feature_nonlinearity"] = "high"
                    elif mean_skewness > 0.5:
                        stats["feature_nonlinearity"] = "medium"
                    else:
                        stats["feature_nonlinearity"] = "low"
            
            # Classification complexity (for classification tasks)
            if task_type == 'classification' and X.shape[1] > 1:
                try:
                    # Use a sample for large datasets
                    if X.shape[0] > 1000:
                        sample_idx = np.random.choice(X.shape[0], 1000, replace=False)
                        X_sample = X.iloc[sample_idx]
                        y_sample = y.iloc[sample_idx]
                    else:
                        X_sample = X
                        y_sample = y
                    
                    # Prepare data (handle categorical features and missing values)
                    X_processed = X_sample.copy()
                    
                    # One-hot encode categorical features
                    for col in categorical_features:
                        if col in X_processed.columns:
                            X_processed = pd.get_dummies(X_processed, columns=[col], drop_first=True)
                    
                    # Fill missing values
                    X_processed = X_processed.select_dtypes(include=np.number).fillna(0)
                    
                    if X_processed.empty:
                        stats["complexity_analysis_error"] = "No numerical features after preprocessing"
                    else:
                        # Standardize features
                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X_processed)
                        
                        # Check for class overlap/separability
                        class_means = []
                        for cls in y_sample.unique():
                            class_indices = y_sample == cls
                            if sum(class_indices) > 0:
                                class_mean = X_scaled[class_indices].mean(axis=0)
                                class_means.append(class_mean)
                        
                        if len(class_means) > 1:
                            # Calculate distances between class means
                            distances = []
                            for i in range(len(class_means)):
                                for j in range(i+1, len(class_means)):
                                    dist = np.linalg.norm(class_means[i] - class_means[j])
                                    distances.append(dist)
                            
                            mean_distance = np.mean(distances)
                            stats["mean_class_separation"] = float(mean_distance)
                            
                            # Class separation assessment
                            if mean_distance < 0.5:
                                stats["class_separation"] = "low"
                            elif mean_distance < 2:
                                stats["class_separation"] = "medium"
                            else:
                                stats["class_separation"] = "high"
                except Exception as e:
                    stats["class_separation_error"] = f"Error in class separation analysis: {str(e)}"
        
        except Exception as e:
            stats["complexity_analysis_error"] = f"Error in complexity analysis: {str(e)}"
        
        return {"complexity": stats}
    
    def recommend_models(self, dataset_profile, top_n=3, prioritize=None):
        """
        Recommend models based on dataset characteristics.
        
        Parameters
        ----------
        dataset_profile : dict
            Dataset characteristics profile from analyze_dataset
        top_n : int
            Number of models to recommend
        prioritize : str, optional
            Aspect to prioritize: 'accuracy', 'speed', 'interpretability', or 'memory'
            
        Returns
        -------
        list
            Recommended models with scores and explanations
        """
        task_type = dataset_profile["task_type"]
        characteristics = dataset_profile["characteristics"]
        
        # Initialize scores for each model
        model_scores = {}
        model_reasons = {}
        
        # Determine eligible models based on task type
        if task_type == 'classification':
            eligible_models = [
                "RandomForest", "GradientBoosting", "XGBoost", "LightGBM", 
                "CatBoost", "LogisticRegression", "SVM", "KNN", 
                "DecisionTree", "NaiveBayes"
            ]
        else:  # regression
            eligible_models = [
                "RandomForest", "GradientBoosting", "XGBoost", "LightGBM", 
                "CatBoost", "LinearRegression", "Ridge", "Lasso", 
                "SVM", "KNN", "DecisionTree"
            ]
        
        # Initialize all models with a base score
        for model in eligible_models:
            model_scores[model] = 10.0  # Base score
            model_reasons[model] = []
        
        # Apply scoring rules based on dataset characteristics
        self._apply_scoring_rules(model_scores, model_reasons, dataset_profile)
        
        # Apply priority-specific scoring boosts
        if prioritize:
            self._apply_priority_boosts(model_scores, model_reasons, prioritize)
        
        # Sort models by score
        ranked_models = sorted(
            [(model, score) for model, score in model_scores.items()],
            key=lambda x: x[1],
            reverse=True
        )
        
        # Prepare result with top N models and their explanations
        recommendations = []
        for model, score in ranked_models[:top_n]:
            recommendations.append({
                "model": model,
                "score": score,
                "profile": self.model_profiles[model],
                "reasons": model_reasons[model]
            })
        
        return recommendations
    
    def _apply_scoring_rules(self, model_scores, model_reasons, dataset_profile):
        """Apply scoring rules based on dataset characteristics."""
        task_type = dataset_profile["task_type"]
        characteristics = dataset_profile["characteristics"]
        basic_stats = characteristics.get("basic_stats", {})
        data_quality = characteristics.get("data_quality", {})
        feature_relationships = characteristics.get("feature_relationships", {})
        complexity = characteristics.get("complexity", {})
        
        # Dataset size rules
        sample_size = basic_stats.get("sample_size_category", "medium")
        if sample_size == "very_small":
            # Prefer simpler models for very small datasets
            self._adjust_score(model_scores, model_reasons, "RandomForest", -2, "Small dataset may cause overfitting")
            self._adjust_score(model_scores, model_reasons, "GradientBoosting", -3, "Small dataset may cause overfitting")
            self._adjust_score(model_scores, model_reasons, "XGBoost", -2, "Small dataset may cause overfitting")
            self._adjust_score(model_scores, model_reasons, "SVM", +3, "Performs well on small datasets")
            self._adjust_score(model_scores, model_reasons, "LogisticRegression", +3, "Good for small datasets to avoid overfitting")
            self._adjust_score(model_scores, model_reasons, "LinearRegression", +3, "Good for small datasets to avoid overfitting")
            self._adjust_score(model_scores, model_reasons, "Ridge", +4, "Regularization helps with small datasets")
            self._adjust_score(model_scores, model_reasons, "NaiveBayes", +3, "Works well with small datasets")
            
        elif sample_size == "small":
            self._adjust_score(model_scores, model_reasons, "XGBoost", -1, "May overfit on smaller datasets without careful tuning")
            self._adjust_score(model_scores, model_reasons, "LightGBM", -1, "Designed for larger datasets")
            self._adjust_score(model_scores, model_reasons, "Ridge", +2, "Regularization helps with smaller datasets")
            self._adjust_score(model_scores, model_reasons, "SVM", +2, "Good performance on smaller datasets")
            
        elif sample_size == "large" or sample_size == "very_large":
            # Prefer scalable models for large datasets
            self._adjust_score(model_scores, model_reasons, "KNN", -5, "Slow inference on large datasets")
            self._adjust_score(model_scores, model_reasons, "SVM", -4, "Slow training on large datasets")
            self._adjust_score(model_scores, model_reasons, "LightGBM", +4, "Optimized for large datasets")
            self._adjust_score(model_scores, model_reasons, "XGBoost", +3, "Handles large datasets efficiently")
            
        # High dimensionality rules
        if basic_stats.get("is_high_dimensional", False):
            self._adjust_score(model_scores, model_reasons, "KNN", -4, "Suffers from curse of dimensionality")
            self._adjust_score(model_scores, model_reasons, "DecisionTree", -2, "May not capture complex feature interactions in high dimensions")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +2, "Works well in high-dimensional spaces")
            self._adjust_score(model_scores, model_reasons, "Lasso", +3, "L1 regularization good for high-dimensional data")
            self._adjust_score(model_scores, model_reasons, "NaiveBayes", +2, "Effective with high-dimensional data")
            
        # Missing value handling
        missing_level = data_quality.get("missing_value_level", "none")
        if missing_level in ["medium", "high"]:
            for model in model_scores.keys():
                if not self.model_profiles[model]["handles_missing_values"]:
                    self._adjust_score(model_scores, model_reasons, model, -2, "Requires missing value imputation")
            
            # Boost models that handle missing values
            self._adjust_score(model_scores, model_reasons, "XGBoost", +3, "Handles missing values natively")
            self._adjust_score(model_scores, model_reasons, "LightGBM", +3, "Handles missing values natively")
            self._adjust_score(model_scores, model_reasons, "CatBoost", +3, "Handles missing values natively")
            
        # Categorical feature handling
        has_categorical = len(dataset_profile.get("categorical_features", [])) > 0
        if has_categorical:
            for model in model_scores.keys():
                if not self.model_profiles[model]["handles_categorical"]:
                    self._adjust_score(model_scores, model_reasons, model, -1, "Requires categorical encoding")
            
            # Boost models that handle categorical features natively
            self._adjust_score(model_scores, model_reasons, "CatBoost", +4, "Excellent with categorical features")
            self._adjust_score(model_scores, model_reasons, "LightGBM", +3, "Handles categorical features natively")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +2, "Works well with categorical features")
            self._adjust_score(model_scores, model_reasons, "NaiveBayes", +2, "Good with categorical features")
            
        # Outliers handling
        outlier_level = data_quality.get("outlier_level", "low")
        if outlier_level in ["medium", "high"]:
            self._adjust_score(model_scores, model_reasons, "LinearRegression", -3, "Sensitive to outliers")
            self._adjust_score(model_scores, model_reasons, "LogisticRegression", -2, "Sensitive to outliers")
            self._adjust_score(model_scores, model_reasons, "SVM", -2, "Can be sensitive to outliers")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +3, "Robust to outliers")
            self._adjust_score(model_scores, model_reasons, "GradientBoosting", +2, "Fairly robust to outliers")
            self._adjust_score(model_scores, model_reasons, "DecisionTree", +1, "Somewhat robust to outliers")
            
        # Feature correlation handling
        corr_level = feature_relationships.get("feature_correlation_level", "medium")
        if corr_level == "high":
            self._adjust_score(model_scores, model_reasons, "NaiveBayes", -3, "Assumes feature independence")
            self._adjust_score(model_scores, model_reasons, "Ridge", +3, "Handles correlated features well")
            self._adjust_score(model_scores, model_reasons, "Lasso", -1, "May be unstable with highly correlated features")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +2, "Handles correlated features well")
            
        # Class imbalance handling (for classification)
        if task_type == 'classification' and basic_stats.get("is_highly_imbalanced", False):
            for model in model_scores.keys():
                if not self.model_profiles[model]["handles_imbalanced"]:
                    self._adjust_score(model_scores, model_reasons, model, -3, "Struggles with highly imbalanced data")
            
            # Boost models that handle imbalanced data well
            self._adjust_score(model_scores, model_reasons, "RandomForest", +2, "Can handle imbalanced data")
            self._adjust_score(model_scores, model_reasons, "GradientBoosting", +2, "Can handle imbalanced data")
            self._adjust_score(model_scores, model_reasons, "XGBoost", +2, "Can handle imbalanced data with scale_pos_weight")
            
        # Non-linearity handling
        nonlinearity = complexity.get("feature_nonlinearity", "medium")
        if nonlinearity == "high":
            self._adjust_score(model_scores, model_reasons, "LinearRegression", -4, "Cannot capture non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "LogisticRegression", -3, "Cannot capture non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "Ridge", -3, "Cannot capture non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "Lasso", -3, "Cannot capture non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +3, "Excellent for non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "GradientBoosting", +3, "Excellent for non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "XGBoost", +3, "Excellent for non-linear relationships")
            self._adjust_score(model_scores, model_reasons, "SVM", +2, "Can handle non-linear relationships with appropriate kernel")
            
        # Class separation (for classification)
        if task_type == 'classification':
            separation = complexity.get("class_separation", "medium")
            if separation == "low":
                self._adjust_score(model_scores, model_reasons, "LogisticRegression", -3, "Struggles with overlapping classes")
                self._adjust_score(model_scores, model_reasons, "KNN", -2, "Struggles with overlapping classes")
                self._adjust_score(model_scores, model_reasons, "SVM", +1, "Can handle some class overlap with soft margin")
                self._adjust_score(model_scores, model_reasons, "XGBoost", +3, "Good at finding complex decision boundaries")
                self._adjust_score(model_scores, model_reasons, "CatBoost", +2, "Good at finding complex decision boundaries")
            elif separation == "high":
                self._adjust_score(model_scores, model_reasons, "LogisticRegression", +2, "Efficient with well-separated classes")
                self._adjust_score(model_scores, model_reasons, "KNN", +2, "Works well with clear class boundaries")
                
        # Binary vs multiclass (for classification)
        if task_type == 'classification':
            if basic_stats.get("classification_type") == "multiclass":
                self._adjust_score(model_scores, model_reasons, "SVM", -1, "Requires one-vs-rest for multiclass")
                self._adjust_score(model_scores, model_reasons, "RandomForest", +2, "Naturally handles multiclass")
                self._adjust_score(model_scores, model_reasons, "KNN", +1, "Naturally handles multiclass")
                self._adjust_score(model_scores, model_reasons, "NaiveBayes", +1, "Good for multiclass problems")
    
    def _apply_priority_boosts(self, model_scores, model_reasons, priority):
        """Apply scoring boosts based on user priority."""
        if priority == 'accuracy':
            # Boost models known for high accuracy
            self._adjust_score(model_scores, model_reasons, "XGBoost", +5, "Prioritized for accuracy")
            self._adjust_score(model_scores, model_reasons, "GradientBoosting", +4, "Prioritized for accuracy")
            self._adjust_score(model_scores, model_reasons, "LightGBM", +4, "Prioritized for accuracy")
            self._adjust_score(model_scores, model_reasons, "CatBoost", +4, "Prioritized for accuracy")
            self._adjust_score(model_scores, model_reasons, "RandomForest", +3, "Good accuracy with less tuning needed")
            
        elif priority == 'speed':
            # Boost models known for fast training/inference
            for model in model_scores.keys():
                training_speed = self.model_profiles[model]["training_speed"]
                inference_speed = self.model_profiles[model]["inference_speed"]
                
                # Training speed boost
                if training_speed == "very fast":
                    self._adjust_score(model_scores, model_reasons, model, +3, "Very fast training")
                elif training_speed == "fast":
                    self._adjust_score(model_scores, model_reasons, model, +2, "Fast training")
                elif training_speed == "slow":
                    self._adjust_score(model_scores, model_reasons, model, -2, "Slow training")
                
                # Inference speed boost
                if inference_speed == "very fast":
                    self._adjust_score(model_scores, model_reasons, model, +3, "Very fast inference")
                elif inference_speed == "fast":
                    self._adjust_score(model_scores, model_reasons, model, +2, "Fast inference")
                
            # Additional specific boosts
            self._adjust_score(model_scores, model_reasons, "LightGBM", +2, "Optimized for speed")
            self._adjust_score(model_scores, model_reasons, "LogisticRegression", +2, "Very efficient")
            self._adjust_score(model_scores, model_reasons, "LinearRegression", +2, "Very efficient")
            
        elif priority == 'interpretability':
            # Boost models known for interpretability
            for model in model_scores.keys():
                interp_level = self.model_profiles[model]["interpretability"]
                
                if interp_level == "high":
                    self._adjust_score(model_scores, model_reasons, model, +5, "High interpretability")
                elif interp_level == "medium":
                    self._adjust_score(model_scores, model_reasons, model, +3, "Moderate interpretability")
                elif interp_level == "low":
                    self._adjust_score(model_scores, model_reasons, model, -1, "Low interpretability")
            
            # Additional specific boosts
            self._adjust_score(model_scores, model_reasons, "DecisionTree", +2, "Provides clear decision rules")
            
        elif priority == 'memory':
            # Boost memory-efficient models
            self._adjust_score(model_scores, model_reasons, "LightGBM", +4, "Memory efficient")
            self._adjust_score(model_scores, model_reasons, "LogisticRegression", +3, "Low memory footprint")
            self._adjust_score(model_scores, model_reasons, "LinearRegression", +3, "Low memory footprint")
            self._adjust_score(model_scores, model_reasons, "KNN", -4, "Stores all training data")
    
    def _adjust_score(self, model_scores, model_reasons, model, adjustment, reason):
        """Helper to adjust a model's score and record the reason."""
        if model in model_scores:
            model_scores[model] += adjustment
            # Record reason with direction
            if adjustment > 0:
                model_reasons[model].append(f"+ {reason}")
            else:
                model_reasons[model].append(f"- {reason}")

# Helper function to get dataset characteristics overview  
def get_dataset_overview(X, y, task_type, categorical_features=None):
    """
    Generate a human-readable overview of dataset characteristics.
    
    Parameters
    ----------
    X : DataFrame
        Feature dataframe
    y : Series
        Target variable
    task_type : str
        Either 'classification' or 'regression'
    categorical_features : list, optional
        List of categorical column names
        
    Returns
    -------
    str
        Human-readable dataset overview
    """
    n_samples, n_features = X.shape
    
    # Get categorical features if not provided
    if categorical_features is None:
        categorical_features = []
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype == 'category':
                categorical_features.append(col)
    
    n_categorical = len(categorical_features)
    n_numerical = n_features - n_categorical
    
    # Missing values
    missing_counts = X.isnull().sum()
    total_missing = missing_counts.sum()
    missing_rate = total_missing / (n_samples * n_features)
    
    # Class distribution for classification
    if task_type == 'classification':
        class_counts = y.value_counts()
        n_classes = len(class_counts)
        class_distribution = {str(k): int(v) for k, v in class_counts.items()}
        
        # Class imbalance
        if n_classes > 1:
            imbalance_ratio = class_counts.max() / class_counts.min()
        else:
            imbalance_ratio = 1.0
    
    # Basic stats for regression
    if task_type == 'regression':
        target_min = float(y.min())
        target_max = float(y.max())
        target_mean = float(y.mean())
        target_std = float(y.std())
    
    # Build overview text
    overview = []
    overview.append(f"## Dataset Overview\n")
    
    # Basic stats
    overview.append(f"### Basic Statistics")
    overview.append(f"- **Samples:** {n_samples}")
    overview.append(f"- **Features:** {n_features} total ({n_numerical} numerical, {n_categorical} categorical)")
    overview.append(f"- **Task type:** {task_type}")
    
    # Missing values
    overview.append(f"\n### Data Quality")
    overview.append(f"- **Missing values:** {total_missing} ({missing_rate:.2%} of all values)")
    if missing_counts.sum() > 0:
        features_with_missing = missing_counts[missing_counts > 0]
        overview.append(f"- **Features with missing values:** {len(features_with_missing)} out of {n_features}")
    
    # Task-specific stats
    if task_type == 'classification':
        overview.append(f"\n### Classification Details")
        overview.append(f"- **Number of classes:** {n_classes}")
        overview.append(f"- **Class distribution:** {class_distribution}")
        if n_classes > 1:
            overview.append(f"- **Class imbalance ratio:** {imbalance_ratio:.2f}")
            if imbalance_ratio > 10:
                overview.append(f"  - *Note: Highly imbalanced dataset*")
            elif imbalance_ratio > 3:
                overview.append(f"  - *Note: Moderately imbalanced dataset*")
    
    elif task_type == 'regression':
        overview.append(f"\n### Regression Target Details")
        overview.append(f"- **Target range:** {target_min:.2f} to {target_max:.2f}")
        overview.append(f"- **Target mean:** {target_mean:.2f}")
        overview.append(f"- **Target standard deviation:** {target_std:.2f}")
    
    return "\n".join(overview)

# Helper function to get model recommendations overview
def get_model_recommendations_overview(recommendations):
    """
    Generate a human-readable overview of model recommendations.
    
    Parameters
    ----------
    recommendations : list
        List of model recommendation dictionaries from recommend_models
        
    Returns
    -------
    str
        Human-readable recommendations overview
    """
    overview = []
    overview.append("## Model Recommendations\n")
    
    for i, rec in enumerate(recommendations):
        model_name = rec["model"]
        score = rec["score"]
        profile = rec["profile"]
        reasons = rec["reasons"]
        
        overview.append(f"### {i+1}. {model_name} (Score: {score:.1f})")
        
        # Key characteristics
        overview.append(f"**Key characteristics:**")
        overview.append(f"- Training speed: {profile['training_speed']}")
        overview.append(f"- Inference speed: {profile['inference_speed']}")
        overview.append(f"- Interpretability: {profile['interpretability']}")
        overview.append(f"- Handles categorical features: {'Yes' if profile['handles_categorical'] else 'No'}")
        overview.append(f"- Handles missing values: {'Yes' if profile['handles_missing_values'] else 'No'}")
        
        # Strengths
        overview.append(f"\n**Strengths:**")
        for strength in profile["strengths"]:
            overview.append(f"- {strength}")
        
        # Weaknesses
        overview.append(f"\n**Weaknesses:**")
        for weakness in profile["weaknesses"]:
            overview.append(f"- {weakness}")
        
        # Recommendation reasons
        overview.append(f"\n**Recommendation reasons:**")
        for reason in reasons:
            overview.append(f"- {reason}")
        
        overview.append("\n")
    
    return "\n".join(overview)