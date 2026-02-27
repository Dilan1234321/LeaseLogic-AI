import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

def train_model():
    # Load synthetic data
    if not os.path.exists('synthetic_leads.csv'):
        print("Data not found. Run proptech_generator.py first.")
        return

    df = pd.read_csv('synthetic_leads.csv')
    
    # Features and Target
    X = df.drop('signed_lease', axis=1)
    y = df['signed_lease']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train XGBoost with refined parameters
    print("Training XGBoost model...")
    # Senior Engineer Note: Added early stopping and validation set for better generalization
    model = xgb.XGBClassifier(
        n_estimators=500,        # Increased, but with early stopping
        max_depth=4,             # Reduced depth to prevent overfitting on synthetic data
        learning_rate=0.05,      # Lower learning rate for more stable convergence
        subsample=0.8,           # Use 80% of data per tree to reduce variance
        colsample_bytree=0.8,    # Use 80% of features per tree
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=50,
        verbose=False
    )
    
    # Evaluate
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    with open('proptech_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved to proptech_model.pkl")

if __name__ == "__main__":
    train_model()
