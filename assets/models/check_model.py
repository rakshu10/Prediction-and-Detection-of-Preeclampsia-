import joblib
import numpy as np


model = joblib.load("preeclampsia_prediction_model.pkl")
sample = np.array([[30, 24.5, 120, 80, 1.2, 2]])
print("Model Type:", type(model))

# If it's sklearn model
if hasattr(model, "feature_names_in_"):
    print("Features Used:", model.feature_names_in_)
else:
    print("Model does not store feature names directly.")

print("Has predict():", hasattr(model, "predict"))
print("Has predict_proba():", hasattr(model, "predict_proba"))
print("n_features_in_:", model.n_features_in_)


prediction = model.predict(sample)
probability = model.predict_proba(sample)

print("Prediction:", prediction)
print("Probability:", probability)
print("Classes:", model.classes_)
