from __future__ import annotations
import os
import argparse
import math
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn


def parse_args():
    p = argparse.ArgumentParser("MLFlow Demo")
    p.add_argument("--csv", default="data/sample.csv")
    p.add_argument("--target", default="quality")
    p.add_argument("--experiment", default="wine-prediction-model")
    p.add_argument("--run", default="experiment-run:7")
    p.add_argument("--n-estimators", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.7)
    p.add_argument("--random-state", type=int, default=100)

    return p.parse_args()


def main():

    args = parse_args()

    ## Set MLFlow Tracking URI
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:7006")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    ## Load CSV

    if not os.path.exists(args.csv):
        raise SystemError(f"CSV not found: {args.csv}")
    
    df = pd.read_csv(args.csv)

    if args.target not in df.columns:
        raise SystemError(f"Target Colums '{args.target}' not found in CSV. Colums: {list(df.columns)}" )
    
    ## Prepare Data

    X = df.drop(columns=[args.target])
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size,
                                                        random_state=args.random_state)
    
    ## Train and log with MLFlow
    with mlflow.start_run(run_name=args.run) as run:

        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("random_state", args.random_state)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))

        ## Train Model
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state            
        )

        model.fit(X_train, y_train)

        ## Predict + Metrics

        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)

        rmse = float(math.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        ## Log Metrics

        mlflow.log_metric("Mean Squared Error: ", mse)
        mlflow.log_metric("Root-Mean Squared Error:", rmse)
        mlflow.log_metric("R2 Score", r2)


if __name__ == "__main__":
    main()