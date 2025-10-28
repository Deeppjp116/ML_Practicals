import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.exceptions import ConvergenceWarning
import warnings

# --- 1. Load and Prepare Data ---

# Define the file path
file_path = 'Datasets/heart - heart.csv'

try:
    # Load the dataset
    data = pd.read_csv(file_path)

    print(f"Successfully loaded '{file_path}'. Found {data.shape[0]} rows and {data.shape[1]} columns.")
    print("First 5 rows of data:\n", data.head())

    # --- 2. Preprocessing ---

    # Handle missing values (if any) by dropping rows with NaNs
    # A more advanced approach might involve imputation
    data = data.dropna()
    print(f"\nData shape after dropping missing values: {data.shape}")

    # Define Features (X) and Target (y)
    # ASSUMPTION: The target column is named 'target' (common in this dataset)
    # It should have values like 0 (no heart disease) and 1 (heart disease)
    if 'target' not in data.columns:
        print("\nError: 'target' column not found in the CSV.")
        print("Please check your CSV file and update the target_column variable.")
        exit()
        
    target_column = 'target'
    X = data.drop(target_column, axis=1)
    y = data[target_column]

    # Convert categorical variables into dummy/indicator variables
    # Logistic regression requires all inputs to be numeric.
    # pd.get_dummies will find columns with text (object type) and convert them.
    # It will also convert numeric columns that represent categories (e.g., 'sex', 'cp')
    # if you list them explicitly, but 'get_dummies' is smart about 'object' types.
    # 'drop_first=True' helps avoid multicollinearity (dummy variable trap).
    X = pd.get_dummies(X, drop_first=True)
    
    print(f"\nFeatures (X) shape after creating dummy variables: {X.shape}")
    print("Final features used for modeling:\n", X.columns.tolist())

    # --- 3. Split Data into Training and Test Sets ---
    
    # We split the data so we can train the model on one set (train)
    # and test its performance on unseen data (test).
    # random_state=42 ensures you get the same split every time you run the code.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    # --- 4. Feature Scaling ---
    
    # As seen in your image, scaling is crucial!
    # Logistic Regression is sensitive to the scale of features.
    # We use StandardScaler to make each feature have a mean of 0 and std dev of 1.
    
    scaler = StandardScaler()
    
    # IMPORTANT: We 'fit_transform' on the training data...
    X_train_scaled = scaler.fit_transform(X_train)
    
    # ...but we ONLY 'transform' the test data.
    # This prevents "data leakage" (learning from the test set).
    X_test_scaled = scaler.transform(X_test)


    # --- 5. Helper Function to Train and Evaluate Models ---
    
    # This function makes it easy to test different models
    def train_and_evaluate(model, model_name, X_train, y_train, X_test, y_test):
        """Trains a model and prints its evaluation metrics."""
        print(f"--- {model_name} ---")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions on the test set
        y_pred = model.predict(X_test)
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        print(f"Accuracy: {accuracy:.4f}")
        print("\nConfusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(report)
        print("-" * 60 + "\n")

    # Suppress warnings about convergence (common when a solver needs more iterations)
    warnings.filterwarnings('ignore', category=ConvergenceWarning)

    # --- 6. Train Models with Different Parameters ---

    # Model 1: Default Parameters
    # C=1.0, penalty='l2', solver='lbfgs'
    model_1 = LogisticRegression(random_state=42)
    train_and_evaluate(model_1, "Model 1: Default Parameters (C=1.0, l2 penalty)",X_train_scaled, y_train, X_test_scaled, y_test)


    # Model 2: Stronger Regularization
    # 'C' is the *inverse* of regularization strength.
    # A smaller 'C' means *stronger* regularization (simpler model).
    model_2 = LogisticRegression(C=0.1, random_state=42)
    train_and_evaluate(model_2, "Model 2: Stronger Regularization (C=0.1, l2 penalty)", 
                       X_train_scaled, y_train, X_test_scaled, y_test)


    # Model 3: L1 Penalty (Lasso)
    # L1 penalty can force some feature coefficients to zero, acting as feature selection.
    # It requires a different solver, like 'liblinear' or 'saga'.
    model_3 = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42)
    train_and_evaluate(model_3, "Model 3: L1 Penalty (C=1.0, solver='liblinear')", 
                       X_train_scaled, y_train, X_test_scaled, y_test)


    # Model 4: Elastic-Net Penalty with 'saga' solver
    # 'elasticnet' is a combination of L1 and L2 penalties.
    # The 'saga' solver is good for large datasets and supports all penalties.
    # It may need more iterations to converge.
    model_4 = LogisticRegression(penalty='elasticnet', C=1.0, solver='saga', 
                                 l1_ratio=0.5, max_iter=1000, random_state=42)
    train_and_evaluate(model_4, "Model 4: Elastic-Net (C=1.0, solver='saga', l1_ratio=0.5)", 
                       X_train_scaled, y_train, X_test_scaled, y_test)

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please make sure 'Heart.csv' is in the same directory as this script.")
except Exception as e:
    print(f"An error occurred: {e}")
