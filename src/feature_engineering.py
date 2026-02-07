import yaml
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def engineer_features(df, target_col):
    # Basic Feature Engineering
    # Example: Interaction term (if meaningful)
    # For synthetic, we'll just scale
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    return X_scaled, y

def main():
    params = load_params()
    input_path = params['data']['interim']
    train_path = params['data']['processed']['train']
    test_path = params['data']['processed']['test']
    test_size = params['data']['test_size']
    random_state = params['base']['random_state']
    target_col = params['base']['target_col']
    
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    print("Engineering features...")
    X, y = engineer_features(df, target_col)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Recombine for saving (or save X and y separately, but for simplicity we keep them together here or separate? 
    # Usually easier to keep them together for DVC tracking of a single file)
    train_df = pd.concat([X_train, y_train.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test, y_test.reset_index(drop=True)], axis=1)
    
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Train data saved to {train_path}")
    print(f"Test data saved to {test_path}")

if __name__ == "__main__":
    main()
