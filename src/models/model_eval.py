import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import json
import pickle

rf= pickle.load(open("./trained-models/model.pkl", "rb"))
test_transform_data = pd.read_csv('./data/feature_engg/test-transformed.csv')
train_transform_data = pd.read_csv('./data/feature_engg/train-transformed.csv')

X_test = test_transform_data.drop('time_taken', axis=1)
y_test = test_transform_data['time_taken']

X_train = train_transform_data.drop('time_taken', axis=1)
y_train = train_transform_data['time_taken']

y_pred = rf.predict(X_test)

# Calculate evaluation metrics
mean_absolute_error = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)


# calculate cross val scores
cv_scores = cross_val_score(rf,
                                X_train,
                                y_train,
                                cv=5,
                                scoring="neg_mean_absolute_error",
                                n_jobs=-1)



metrics_dict={
    'mean_absolute_error': mean_absolute_error,
    'r2': r2,
    'cross_val_scores': cv_scores.tolist()
}

with open('metrics.json', 'w') as file:
    json.dump(metrics_dict, file, indent=4)
