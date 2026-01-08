import pandas as pd
import numpy as np
import os
import json

def load_data(file_path):
    """
    Loads data from a file based on its extension.
    
    Parameters:
    -----------
    file_path : str
        Path to the data file
        
    Returns:
    --------
    DataFrame
        Pandas DataFrame containing the loaded data
    """
    # Get file extension
    ext = get_file_extension(file_path)
    
    # Load data based on extension
    if ext == '.csv':
        return pd.read_csv(file_path)
    elif ext in ['.xlsx', '.xls']:
        return pd.read_excel(file_path)
    elif ext == '.json':
        return pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

def get_file_extension(file_path):
    """
    Extracts the file extension from a file path.
    
    Parameters:
    -----------
    file_path : str
        Path to the file
        
    Returns:
    --------
    str
        File extension with the leading dot
    """
    return os.path.splitext(file_path)[1].lower()

def format_time(seconds):
    """
    Formats time in seconds to a human-readable string.
    
    Parameters:
    -----------
    seconds : float
        Time in seconds
        
    Returns:
    --------
    str
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    elif seconds < 3600:
        minutes = seconds // 60
        remaining_seconds = seconds % 60
        return f"{int(minutes)} min {int(remaining_seconds)} sec"
    else:
        hours = seconds // 3600
        remaining_seconds = seconds % 3600
        minutes = remaining_seconds // 60
        seconds = remaining_seconds % 60
        return f"{int(hours)} hr {int(minutes)} min {int(seconds)} sec"

def create_report(model_results, dataset_info, preprocessing_options):
    """
    Creates a report summarizing the benchmarking results.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    dataset_info : dict
        Dictionary containing dataset information
    preprocessing_options : dict
        Dictionary containing preprocessing options
        
    Returns:
    --------
    str
        HTML string containing the report
    """
    # Create HTML report
    html = """
    <html>
    <head>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .header { text-align: center; margin-bottom: 30px; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
            th, td { padding: 8px; text-align: left; border-bottom: 1px solid #ddd; }
            th { background-color: #f2f2f2; }
            .section { margin-top: 30px; margin-bottom: 20px; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Model Benchmarking Report</h1>
            <p>Generated on: {date}</p>
        </div>
        
        <div class="section">
            <h2>Dataset Information</h2>
            <table>
                <tr><th>Property</th><th>Value</th></tr>
                <tr><td>Dataset Size</td><td>{dataset_size}</td></tr>
                <tr><td>Target Variable</td><td>{target}</td></tr>
                <tr><td>Task Type</td><td>{task_type}</td></tr>
                <tr><td>Number of Features</td><td>{num_features}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>Preprocessing</h2>
            <table>
                <tr><th>Option</th><th>Value</th></tr>
                {preprocessing_rows}
            </table>
        </div>
        
        <div class="section">
            <h2>Model Performance</h2>
            <table>
                <tr>
                    <th>Model</th>
                    {metric_headers}
                    <th>Training Time</th>
                </tr>
                {model_rows}
            </table>
        </div>
    </body>
    </html>
    """
    
    # Format preprocessing rows
    preprocessing_rows = ""
    for option, value in preprocessing_options.items():
        preprocessing_rows += f"<tr><td>{option}</td><td>{value}</td></tr>"
    
    # Format metric headers
    metric_headers = ""
    for metric in list(next(iter(model_results.values()))["metrics"].keys()):
        metric_headers += f"<th>{metric}</th>"
    
    # Format model rows
    model_rows = ""
    for model_name, result in model_results.items():
        row = f"<tr><td>{model_name}</td>"
        
        for metric, value in result["metrics"].items():
            row += f"<td>{value:.4f}</td>"
        
        row += f"<td>{format_time(result['training_time'])}</td></tr>"
        model_rows += row
    
    # Format HTML
    from datetime import datetime
    html = html.format(
        date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        dataset_size=f"{dataset_info['num_rows']} rows",
        target=dataset_info["target"],
        task_type=dataset_info["task_type"],
        num_features=dataset_info["num_features"],
        preprocessing_rows=preprocessing_rows,
        metric_headers=metric_headers,
        model_rows=model_rows
    )
    
    return html

def export_results_to_json(model_results, file_path):
    """
    Exports model results to a JSON file.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary containing model results
    file_path : str
        Path to save the JSON file
        
    Returns:
    --------
    bool
        True if successful, False otherwise
    """
    # Create serializable dictionary
    export_data = {}
    
    for model_name, result in model_results.items():
        export_data[model_name] = {
            "metrics": result["metrics"],
            "training_time": result["training_time"]
        }
    
    # Write to file
    try:
        with open(file_path, 'w') as f:
            json.dump(export_data, f, indent=4)
        return True
    except Exception as e:
        print(f"Error exporting results: {str(e)}")
        return False
