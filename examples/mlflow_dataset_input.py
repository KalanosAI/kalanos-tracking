"""Requires the mlflow extra. Run with: python examples/mlflow_dataset_input.py audit.json output-dir

Attaches a saved Kalanos audit to a dataset input (mlflow.log_input tags), then
logs the full audit as step-0 metrics and tags on the same run. Uses a tiny
in-memory dataset, so no download is needed. log_input is experimental in MLflow.
"""
import sys
from pathlib import Path
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from kalanos_tracking import load_assessment, log_dataset_input, log_to_mlflow

output = Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f'sqlite:///{output / "mlflow.db"}')
client = MlflowClient()
experiment = client.create_experiment('kalanos-dataset-input', artifact_location=(output / 'artifacts').as_uri())
assessment = load_assessment(sys.argv[1])
dataset = mlflow.data.from_pandas(pd.DataFrame({'episode': [0]}), name='audited-dataset')
with mlflow.start_run(experiment_id=experiment) as run:
    first = log_dataset_input(assessment, dataset=dataset, run_id=run.info.run_id,
                              client=client, strict=True)
    second = log_to_mlflow(assessment, run_id=run.info.run_id, client=client,
                           artifact='summary', strict=True)
    assert first.status == second.status == 'logged'
    saved = client.get_run(run.info.run_id)
    tags = {t.key: t.value for t in saved.inputs.dataset_inputs[0].tags}
    assert tags['kalanos.report_sha256'] == assessment.sha256
    print(first, second, tags)
