import yaml
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import os

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def generate_data(params):
    n_samples = params['data_source']['n_samples']
    n_features = params['data_source']['n_features']
    n_informative = params['data_source']['informative_features']
    n_redundant = params['data_source']['redundant_features']
    random_state = params['base']['random_state']
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        random_state=random_state
    )
    
    # Create DataFrame
    cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df['conversion'] = y
    
    # Add some noise/randomness to simulate real campaign data
    df['campaign_id'] = np.random.randint(1, 100, size=n_samples)
    
    return df

def save_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Data saved to {path}")

if __name__ == "__main__":
    params = load_params()
    df = generate_data(params)
    save_data(df, params['data']['raw'])
