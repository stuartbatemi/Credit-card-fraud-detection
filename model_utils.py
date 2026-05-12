import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def load_and_split(file_path):
    """Loads the CSV and splits it into X and y."""
    df = pd.read_csv(file_path)
    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y

def apply_smote(X_train, y_train):
    """Generates synthetic data to balance the classes."""
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, y_res

def train_model(X_train, y_train):
    """Trains the Random Forest model."""
    # Using max_depth=10 to prevent overfitting on synthetic data
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Evaluates the model using a custom threshold."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    print(f"--- Evaluation at Threshold: {threshold} ---")
    print(classification_report(y_test, preds))
    return confusion_matrix(y_test, preds)