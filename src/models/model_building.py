import pandas as pd
import yaml
import joblib
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
from sklearn.model_selection import train_test_split
import os
import pickle

train_transform_data = pd.read_csv('./data/feature_engg/train-transformed.csv')

X_train = train_transform_data.drop('time_taken', axis=1)
y_train = train_transform_data['time_taken']

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

rf_model.fit(X_train, y_train)

#save the model
# Create models directory
os.makedirs("./trained-models" , exist_ok=True)

# Save the trained model
with open("./trained-models/model.pkl", "wb") as file:
    pickle.dump(rf_model, file)