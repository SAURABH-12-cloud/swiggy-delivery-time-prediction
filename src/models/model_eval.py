import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import json
import pickle

# Load the trained model
def load_model(model_path: str):
    with open(model_path, "rb") as file:
        rf = pickle.load(file)
    return rf

# Load the transformed data
def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path)

# Separate independent and dependent variables
def make_X_and_y(data: pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y

# Predict on the test data
def make_predictions(rf, X_test: pd.DataFrame):
    y_pred = rf.predict(X_test)
    return y_pred


# Calculate evaluation metrics
def calculate_metrics(y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mae, r2

# Calculate cross-validation scores
def calculate_cv_scores(rf, X_train, y_train):

    cv_scores = cross_val_score(
        rf,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    return cv_scores

# Create metrics dictionary
def create_metrics_dict(mean_absolute_error, r2, cv_scores):

    metrics_dict = {
        "mean_absolute_error": mean_absolute_error,
        "r2": r2,
        "cross_val_scores": cv_scores.tolist()
    }

    return metrics_dict


# Save the evaluation metrics
def save_metrics(metrics_dict: dict, file_path: str):
    with open(file_path, "w") as file:
        json.dump(metrics_dict, file, indent=4)


def main():

    # Load the trained model
    rf = load_model(model_path="./trained-models/model.pkl")

    # Load the transformed test and train data
    test_transform_data = load_data(
        data_path="./data/feature_engg/test-transformed.csv"
    )

    train_transform_data = load_data(
        data_path="./data/feature_engg/train-transformed.csv"
    )

    # Separate X_test and y_test
    X_test, y_test = make_X_and_y(
        data=test_transform_data,
        target_column="time_taken"
    )

    # Separate X_train and y_train
    X_train, y_train = make_X_and_y(
        data=train_transform_data,
        target_column="time_taken"
    )

    # Predict on the test data
    y_pred = make_predictions(rf=rf, X_test=X_test)

    # Calculate evaluation metrics
    mean_absolute_error, r2 = calculate_metrics(
        y_test=y_test,
        y_pred=y_pred
    )

    # Calculate cross-validation scores
    cv_scores = calculate_cv_scores(
        rf=rf,
        X_train=X_train,
        y_train=y_train
    )

    # Create metrics dictionary
    metrics_dict = create_metrics_dict(
        mean_absolute_error=mean_absolute_error,
        r2=r2,
        cv_scores=cv_scores
    )

    # Save the evaluation metrics
    save_metrics(
        metrics_dict=metrics_dict,
        file_path="metrics.json"
    )


if __name__ == "__main__":
    main()



