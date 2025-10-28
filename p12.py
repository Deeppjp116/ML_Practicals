import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler

def perform_gradient_descent(filename, learning_rate=0.01, n_iterations=1000):
    print(f"\n--- Processing file for Gradient Descent: {filename} ---")
    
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
        print("Error: Not enough data to perform gradient descent.")
        return
        
    if cleaned_data.shape[1] < 2:
        print("Error: Need at least one feature column and one target column.")
        return

    X_data = cleaned_data.iloc[:, :-1]
    y_data = cleaned_data.iloc[:, -1]
    
    print(f"Using features: {list(X_data.columns)}")
    print(f"Assuming target variable: {y_data.name}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_data)
    
    X = X_scaled
    y = y_data.values
    
    m, n_features = X.shape
    theta = np.zeros(n_features)
    b = 0
    
    print(f"Starting Gradient Descent with learning rate={learning_rate}, iterations={n_iterations}")
    
    for i in range(n_iterations):
        y_pred = np.dot(X, theta) + b
        
        cost = (1 / (2 * m)) * np.sum(np.square(y_pred - y))
        
        dj_dtheta = (1 / m) * np.dot(X.T, (y_pred - y))
        dj_db = (1 / m) * np.sum(y_pred - y)
        
        theta = theta - learning_rate * dj_dtheta
        b = b - learning_rate * dj_db
        
        if i % 100 == 0 or i == n_iterations - 1:
            print(f"Iteration {i}: Cost {cost:.4f}")
            
    print("Gradient Descent completed.")
    print(f"Final model weights (theta): {theta}")
    print(f"Final model bias (b): {b:.4f}")
    print("------------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    perform_gradient_descent('Datasets/heart - heart.csv', learning_rate=0.01, n_iterations=1000)

