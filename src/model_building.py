import yaml
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def train_model(X_train, y_train, params):
    # Enable MLflow
    mlflow.set_experiment("marketing_campaign_experiment")
    
    with mlflow.start_run():
        n_estimators = params['model']['n_estimators']
        max_depth = params['model']['max_depth']
        min_samples_split = params['model']['min_samples_split']
        random_state = params['base']['random_state']
        
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_split", min_samples_split)
        
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
        
        print("Training model...")
        clf.fit(X_train, y_train)
        
        mlflow.sklearn.log_model(clf, "model")
        
        return clf

def main():
    params = load_params()
    train_path = params['data']['processed']['train']
    model_path = os.path.join("models", "model.pkl")
    target_col = params['base']['target_col']
    
    print(f"Loading data from {train_path}...")
    train_df = pd.read_csv(train_path)
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    
    clf = train_model(X_train, y_train, params)
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
    
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
