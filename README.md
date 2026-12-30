# Scania truck fault detection

This project uses XGBoost to identify faults in a truck’s air pressure system (APS) from 170 anonymized measurements. Every truck in the dataset already has a fault. The model can’t tell you when a truck will break down.

On the test set, the model caught **353 of 375 APS faults**. It missed 22 and raised 242 false alarms.

You can train the model and try the FastAPI app locally or [run the pipeline on AWS](docs/aws.md).

## Run locally

Use Python 3.12 on Linux x86-64 with `libgomp1` installed. Run these commands from the project root. You don’t need AWS credentials.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train the model and start the API. The first run downloads the [Scania dataset from UCI](https://doi.org/10.24432/C51S51) into `data/`. The training script saves the model, data splits and evaluation report in `out/`.

```bash
python -m vehicle_failure.training.run_local
LOCAL_MODEL_DIR=out/model python -m uvicorn vehicle_failure.serving.api:app --port 8000
```

## Endpoint examples

Leave the server running and open a second terminal in the project root. Try the requests below or paste either [APS](examples/aps-fault.json) or [non-APS](examples/non-aps-fault.json) JSON into `POST /predict` in [Swagger UI](http://localhost:8000/docs).

A score at or above the threshold gives label `1` (APS). Anything lower gives label `0` (another fault). The score isn’t a calibrated probability.

### APS fault detected

```bash
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/aps-fault.json
```

```json
{
  "label": 1,
  "score": 0.9258907437324524,
  "threshold": 0.011728395707905293
}
```

![Swagger UI showing the start of the APS record in the POST /predict request body](docs/images/swaggerp1.png)

![Swagger UI showing HTTP 200 and label 1 for an APS fault](docs/images/swaggerp2.png)

### Other fault

```bash
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/non-aps-fault.json
```

```json
{
  "label": 0,
  "score": 0.000029501166864065453,
  "threshold": 0.011728395707905293
}
```

![Swagger UI showing HTTP 200 and label 0 for a fault unrelated to the APS](docs/images/secondresponse.png)

For your own request, get the 170 feature names from [GET /features](http://localhost:8000/features). Include every name in the `features` object. Use `null` for missing values and provide at least one number.

## Results

Only 375 of the 16,000 test records had an APS fault. Predicting “other fault” every time would give 97.66% accuracy and miss all 375.

The UCI benchmark counts a missed APS fault as 500 cost units and a false alarm as 10. That’s why the training script picks the threshold with the lowest validation cost.

| Test result | Always predict “other fault” | XGBoost |
| --- | ---: | ---: |
| APS faults detected | 0 | 353 |
| APS faults missed | 375 | 22 |
| False alarms | 0 | 242 |
| Other faults correctly classified | 15,625 | 15,383 |
| Total cost | 187,500 | 13,420 |

XGBoost cut benchmark cost by 92.84%. Recall was 94.13% and precision was 59.33%, so about two in five alerts were false alarms. The cost figures use benchmark units. For a real fleet, you’d need to check the threshold against actual inspection and repair costs.

## Training

The [training script](vehicle_failure/training/run_local.py) splits the 60,000 development records into 48,000 for training and 12,000 for validation. Both sets keep the same share of APS faults. The official test set stays separate until evaluation.

The script tries six combinations of tree depth (4 or 7) and APS class weight (1, √59 or 59). It picks the model and threshold with the lowest validation cost. Average precision breaks ties.

The selected model used depth 7, a class weight of 1 and 218 boosting rounds. The script saves it with its threshold of 0.011728. The [local report](results/local-evaluation.json) and [SageMaker report](results/sagemaker-evaluation.json) show the same test results.

## Run on AWS

The [SageMaker pipeline](vehicle_failure/aws/pipeline.py) prepares the data, trains XGBoost, evaluates the model and registers it for manual approval. The two “Process data” steps in the screenshot handle data preparation and evaluation.

![Completed SageMaker pipeline](docs/images/pipelineDAG.png)

For the demo, FastAPI ran locally and sent requests to the approved version 2 model on SageMaker in Ohio (`us-east-2`). Both example requests returned the same predictions as the local model.

![ScaniaAPS model group in SageMaker Model Registry](docs/images/modelregistry.png)

Follow the [AWS setup and deployment guide](docs/aws.md) to check quotas, publish the Docker image, run the pipeline and deploy a model. AWS charges may apply. [Remove the endpoint](docs/aws.md#remove-the-demo-endpoint) after testing.

## Code guide

- [Data preparation](vehicle_failure/training/dataset.py) checks the download, validates the records and splits the data.
- [Training](vehicle_failure/training/train_model.py) and [metrics](vehicle_failure/training/metrics.py) handle the six trials and threshold selection.
- [Evaluation](vehicle_failure/training/evaluate_model.py) scores the saved model on the test set.
- [FastAPI](vehicle_failure/serving/api.py) checks requests and runs predictions locally or through SageMaker.

To run the tests and write the SageMaker pipeline definition locally, use the same virtual environment.

```bash
python -m pytest -q
mkdir -p out
python -m vehicle_failure.aws.pipeline compile > out/pipeline.json
```
