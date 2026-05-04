import argparse
import joblib
import json

model = joblib.load("models/best_model.pkl")

parser = argparse.ArgumentParser()

parser.add_argument("--animal_weight_kg", type=float, required=True)
parser.add_argument("--condition_severity", type=int, required=True)
parser.add_argument("--treatment_type_index", type=int, required=True)
parser.add_argument("--animal_age_years", type=float, required=True)

args = parser.parse_args()

features = [[
    args.animal_weight_kg,
    args.condition_severity,
    args.treatment_type_index,
    args.animal_age_years
]]

prediction = model.predict(features)[0]

output = {
    "image_name": "vetpulse-predictor",
    "image_tag": "v1",
    "base_image": "python:3.11-slim",
    "test_input": vars(args),
    "prediction": float(prediction)
}

with open("results/step2_s3.json", "w") as f:
    json.dump(output, f, indent=4)

print(prediction)