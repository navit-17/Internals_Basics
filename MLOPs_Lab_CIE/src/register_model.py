import mlflow
from mlflow.tracking import MlflowClient
import json

client = MlflowClient()

experiment = client.get_experiment_by_name("vetpulse-recovery-days")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.rmse ASC"]
)

if len(runs) == 0:
    raise Exception("No MLflow runs found.")

best_run = runs[0]
run_id = best_run.info.run_id

model_uri = f"runs:/{run_id}/model"

result = mlflow.register_model(
    model_uri,
    "vetpulse-recovery-days-predictor"
)

output = {
    "registered_model_name": "vetpulse-recovery-days-predictor",
    "version": result.version,
    "run_id": run_id,
    "source_metric": "rmse",
    "source_metric_value": best_run.data.metrics["rmse"]
}

with open("results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)