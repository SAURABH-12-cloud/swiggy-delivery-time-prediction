import pandas as pd
import yaml
import joblib
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
from sklearn.model_selection import train_test_split
import os
import pickle

# Load hyperparameters from params.yaml
def load_params(params_path: str):

    return yaml.safe_load(open(params_path, "r"))[
        "model_building"
    ]["Random_Forest"]


# Load the transformed training data
def load_data(data_path: str) -> pd.DataFrame:

    return pd.read_csv(data_path)

# Separate independent and dependent variables
def make_X_and_y(data: pd.DataFrame, target_column: str):

    X = data.drop(columns=[target_column])
    y = data[target_column]

    return X, y


# Create the Random Forest model
def create_model(rf_hp):

    rf_model = RandomForestRegressor(
        n_estimators=rf_hp["n_estimators"],
        random_state=42,
        max_depth=rf_hp["max_depth"],
        max_features=rf_hp["max_features"],
        min_samples_split=rf_hp["min_samples_split"],
        min_samples_leaf=rf_hp["min_samples_leaf"],
        max_samples=rf_hp["max_samples"],
        verbose=1,
        n_jobs=-1
    )

    return rf_model

# Train the Random Forest model
def train_model(rf_model, X_train: pd.DataFrame, y_train: pd.Series):

    rf_model.fit(X_train, y_train)

    return rf_model

# Save the trained model
def save_model(rf_model, model_path: str):

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    with open(model_path, "wb") as file:
        pickle.dump(rf_model, file)

def main():

    # Load the hyperparameters
    rf_hp = load_params(params_path="params.yaml")

    # Load the transformed training data
    train_transform_data = load_data(
        data_path="./data/feature_engg/train-transformed.csv"
    )

    # Separate X_train and y_train
    X_train, y_train = make_X_and_y(
        data=train_transform_data,
        target_column="time_taken"
    )

    # Create the Random Forest model
    rf_model = create_model(rf_hp=rf_hp)

    # Train the Random Forest model
    rf_model = train_model(
        rf_model=rf_model,
        X_train=X_train,
        y_train=y_train
    )

    # Save the trained model
    save_model(
        rf_model=rf_model,
        model_path="./trained-models/model.pkl"
    )


if __name__ == "__main__":
    main()

