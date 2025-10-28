import pandas as pd
import warnings
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import numpy as np

def perform_kfold_cv(filename, n_splits=10):
    print(f"\n--- Processing file for K-Fold Cross-Validation: {filename} ---")
    
    try:
        data = pd.read_csv(filename)
        print(f"Successfully loaded '{filename}'. Found {len(data)} rows.")
    except FileNotFoundError:
        print(f"Error: '{filename}' not found.")
        print("Please make sure the file is in the same directory as this script.")
        return
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return
        
    numeric_data = data.select_dtypes(include=['number'])
    
    if numeric_data.empty:
        print("Error: No numeric columns found in the dataset.")
        return
        
    cleaned_data = numeric_data.dropna()
    
    if len(cleaned_data) < 2:
        print("Error: Not enough data to perform classification.")
        return
        
    if cleaned_data.shape[1] < 2:
        print("Error: Need at least one feature column and one target column.")
        return

    X = cleaned_data.iloc[:, :-1]
    y = cleaned_data.iloc[:, -1]
    
    print(f"Using features: {list(X.columns)}")
    print(f"Assuming target variable: {y.name}")

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    print(f"Performing {n_splits}-Fold Cross-Validation...")
    
    scores = cross_val_score(pipeline, X, y, cv=kf, scoring='accuracy')
    
    print("\n--- Results ---")
    for i, score in enumerate(scores):
        print(f"Fold {i+1} Accuracy: {score:.4f}")
        
    print("\nSummary:")
    print(f"Average Accuracy: {np.mean(scores):.4f}")
    print(f"Standard Deviation: {np.std(scores):.4f}")
    print("------------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    perform_kfold_cv('Datasets/heart - heart.csv', n_splits=10)
