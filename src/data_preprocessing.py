import yaml
import pandas as pd
import os

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def preprocess_data(df):
    # In this synthetic dataset, we might not have much cleanup, but we'll add a step
    # Example: duplicate removal
    initial_shape = df.shape
    df = df.drop_duplicates()
    final_shape = df.shape
    print(f"Removed {initial_shape[0] - final_shape[0]} duplicates.")
    
    # Example: filling missing values (none in make_classification but good practice)
    df = df.fillna(0)
    
    return df

def main():
    params = load_params()
    input_path = params['data']['raw']
    output_path = params['data']['interim']
    
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    print("Preprocessing data...")
    df_clean = preprocess_data(df)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    main()
