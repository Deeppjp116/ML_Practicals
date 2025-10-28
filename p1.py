import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

def main():
    # load dataset
    path = "/media/deep/D18/Ganpat Docs/sem3/ml/ml Practicals/Datasets/heart - heart.csv"
    df = pd.read_csv(path)

    # features / target
    X = df.drop(columns=["target"])
    y = df["target"]

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.mean())


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # logistic regression with default parameters
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    # predictions and probabilities
    y_pred = model.predict(X_test_scaled)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        # fallback: use decision_function if no predict_proba
        y_proba = model.decision_function(X_test_scaled)

    # evaluation
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    clf_report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC:  {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(clf_report)

if __name__ == "__main__":
    main()