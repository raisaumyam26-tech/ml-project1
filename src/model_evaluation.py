import yaml
import pandas as pd
import pickle
import json
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def evaluate_model(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred)
    }
    
    return metrics

def main():
    params = load_params()
    test_path = params['data']['processed']['test']
    model_path = os.path.join("models", "model.pkl")
    metrics_path = os.path.join("reports", "metrics.json")
    target_col = params['base']['target_col']
    
    print(f"Loading data from {test_path}...")
    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    print(f"Loading model from {model_path}...")
    with open(model_path, "rb") as f:
        clf = pickle.load(f)
    
    print("Evaluating model...")
    metrics = evaluate_model(clf, X_test, y_test)
    
    # Log metrics to MLflow (assuming active run or new run? Better to be in the same experiment)
    # Since this is a separate stage in DVC, it might be a new run unless we share run_id.
    # For simplicity, we just log to a new run or the same experiment.
    mlflow.set_experiment("marketing_campaign_experiment")
    with mlflow.start_run():
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
    
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()
