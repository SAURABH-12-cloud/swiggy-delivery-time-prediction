import pandas as pd
import yaml
import joblib
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path
from sklearn.model_selection import train_test_split
import os
import pickle

rf_hp = yaml.safe_load(open('params.yaml', 'r'))['model_building']['Random_Forest']

train_transform_data = pd.read_csv('./data/feature_engg/train-transformed.csv')

X_train = train_transform_data.drop('time_taken', axis=1)
y_train = train_transform_data['time_taken']

rf_model = RandomForestRegressor(
    n_estimators=rf_hp['n_estimators'],
    random_state=42,
    max_depth=rf_hp['max_depth'],
    max_features=rf_hp['max_features'],
    min_samples_split=rf_hp['min_samples_split'],
    min_samples_leaf=rf_hp['min_samples_leaf'],
    max_samples=rf_hp['max_samples'],
    verbose=1,
    n_jobs=-1,
)

rf_model.fit(X_train, y_train)

#save the model
# Create models directory
os.makedirs("./trained-models" , exist_ok=True)

# Save the trained model
with open("./trained-models/model.pkl", "wb") as file:
    pickle.dump(rf_model, file)