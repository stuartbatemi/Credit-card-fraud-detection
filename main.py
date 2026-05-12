import joblib
from sklearn.model_selection import train_test_split
from model_utils import load_and_split, apply_smote, train_model, evaluate_model

def run_project():
    # 1. Load Data
    print("Loading data...")
    X, y = load_and_split('creditcard/creditcard.csv')
    
    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. SMOTE
    print("Balancing dataset with SMOTE...")
    X_res, y_res = apply_smote(X_train, y_train)
    
    # 4. Train
    print("Training Random Forest")
    clf = train_model(X_res, y_res)
    
    # 5. Evaluate
    # We use 0.3 because we're being cost-sensitive (catching more fraud)
    cm = evaluate_model(clf, X_test, y_test, threshold=0.3)
    print("Confusion Matrix Result:")
    print(cm)
    
    # 6. Save the model for production
    joblib.dump(clf, 'fraud_model.pkl')
    print("Project complete! 'fraud_model.pkl' is ready for deployment.")

if __name__ == "__main__":
    run_project()
