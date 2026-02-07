# Marketing Campaign Performance Analysis MLOps Pipeline

This repository contains a reproducible machine learning pipeline to analyze and predict marketing campaign performance. It leverages DVC for data versioning and pipeline orchestration, and MLflow for experiment tracking.

## Project Structure

- `src/`: Source code for the ML pipeline steps.
- `data/`: Directory for data storage (raw, interim, processed).
- `models/`: Directory for trained models.
- `reports/`: Directory for metrics and reports.
- `params.yaml`: Configuration file for parameters.
- `dvc.yaml`: DVC pipeline definition.
- `requirements.txt`: Python dependencies.

## Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd ml_project1
    ```

2.  **Create and activate a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Running the Pipeline

The entire pipeline is orchestrated by DVC. To run the pipeline from end-to-end:

```bash
dvc repro
```

This command will execute the stages defined in `dvc.yaml` in the correct order:
1.  **Data Ingestion**: Generates synthetic marketing campaign data.
2.  **Data Preprocessing**: Cleans and prepares the data.
3.  **Feature Engineering**: Creates features and splits data into train/test sets.
4.  **Model Training**: Trains a Random Forest classifier.
5.  **Model Evaluation**: Evaluates the model and logs metrics.

## Experiment Tracking (MLflow)

MLflow is used to track experiments and metrics. To view the MLflow UI:

```bash
mlflow ui
```

Open your browser and navigate to `http://localhost:5000` to visualize experiment runs and compare metrics.

## Configuration

All configurable parameters are located in `params.yaml`. You can modify:
- Data generation parameters (`n_samples`, `n_features`, etc.)
- Model hyperparameters (`n_estimators`, `max_depth`, etc.)
- Paths and random seeds.

Updating `params.yaml` and running `dvc repro` will automatically re-run only the necessary stages of the pipeline.

## DVC Usage

- **Track Data**: Data files are tracked by DVC.
- **Reproducibility**: `dvc.lock` captures the exact state of the pipeline (data versions, code versions, parameters) for reproducibility.
