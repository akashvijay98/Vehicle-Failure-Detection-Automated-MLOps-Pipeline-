# Scania truck fault detection with SageMaker and XGBoost

When a truck comes in with a known fault, should a technician investigate the **air pressure system (APS)**? This project uses 170 anonymized measurements to classify the fault and automates training, evaluation and model registration in Amazon SageMaker. A local FastAPI gateway served predictions from the deployed model.

On 16,000 held-out records, the model **detected 353 of 375 APS faults** and **reduced benchmark cost by 92.84%** compared with always classifying faults as unrelated to the APS. It also raised 242 false alarms.

[Endpoint examples](#endpoint-examples) · [Evaluation report](results/sagemaker-evaluation.json) · [Code guide](#code-guide) · [Pipeline code](vehicle_failure/aws/pipeline.py) · [Run locally](#run-locally) · [Run on AWS](#run-on-aws)

## SageMaker pipeline

![Completed SageMaker pipeline showing preprocessing, training, evaluation and model registration with green check marks](docs/images/pipelineDAG.png)

The two **Process data** nodes serve different purposes. The first prepares the dataset. The second evaluates the trained model using test records that bypass training.

| Stage | What happens | Output |
| --- | --- | --- |
| 1. Preprocess | Verify the archive checksum, labels, row counts and feature order. Preserve missing measurements for XGBoost. | Training, validation and test sets in S3 |
| 2. Tune and train | Compare six XGBoost configurations and choose a decision threshold using validation data. | Model archive with feature names, threshold and trial results |
| 3. Evaluate | Score the selected model on the official test set. | `evaluation.json` and a sample API request |
| 4. Register | Register the evaluated model archive in SageMaker Model Registry. | A version in the `ScaniaAPS` group for manual review |

## Why optimize for cost?

Only 2.34% of the test records involve the APS. A classifier that always predicts an unrelated fault would achieve **97.66% accuracy** while missing every APS fault. The benchmark assigns 500 cost units to a missed fault and 10 to a false alarm, making a miss 50 times as expensive.

| Test outcome | Always predict unrelated | Selected XGBoost model |
| --- | ---: | ---: |
| APS faults detected | 0 | 353 |
| APS faults missed | 375 | 22 |
| False alarms | 0 | 242 |
| Unrelated faults correctly classified | 15,625 | 15,383 |
| **Total benchmark cost** | **187,500** | **13,420** |

The model's cost is `22 × 500 + 242 × 10 = 13,420`. **Recall was 94.13%**, **precision was 59.33%** and **average precision was 0.9304**. About two in five alerts were false alarms. A fleet operator would need to validate the threshold against actual inspection costs and representative fleet data before using it in service.

These figures measure benchmark cost in abstract units. The dataset covers trucks with known faults, so the model cannot establish whether a truck is healthy or predict when a failure will occur.

## How the model was selected

The [UCI APS Failure at Scania Trucks dataset](https://doi.org/10.24432/C51S51) contains 76,000 records from Scania CV AB. A stratified split with seed 42 preserves the class balance within the development data.

| Split | Records | APS faults | Purpose |
| --- | ---: | ---: | --- |
| Training | 48,000 | 800 | Fit XGBoost trees |
| Validation | 12,000 | 200 | Choose the model and threshold |
| Official test | 16,000 | 375 | Measure final performance |

- **Training.** Each trial uses one of two tree depths (4 or 7) and one of three positive-class weights (1, √59 or 59). Training stops early based on validation precision–recall area.
- **Selection.** Each trial searches for the threshold with the lowest validation cost. Average precision breaks ties. The winner used depth 7, weight 1, 218 boosting rounds and a threshold of 0.011728.
- **Reproducibility.** The winning model and threshold are saved together without refitting. The [pipeline report](results/sagemaker-evaluation.json) and [local report](results/local-evaluation.json) match across all six trials, the selected model, test metrics and source checksum.

## Deployment and inference

The `ScaniaAPSManual` pipeline registered **Version 2** in SageMaker Model Registry. After a review of the [evaluation report](results/sagemaker-evaluation.json) in S3 and manual approval, [manage_endpoint.py](vehicle_failure/aws/manage_endpoint.py) deployed the model to `scania-aps-v2` on one `ml.m5.xlarge` instance in Ohio (`us-east-2`).

<details>
<summary>View the model registry in SageMaker Studio</summary>

![SageMaker Studio showing the ScaniaAPS model group](docs/images/modelregistry.png)

</details>

During the demo, Swagger UI sent each request to the [FastAPI gateway](vehicle_failure/serving/api.py) on the laptop. FastAPI validated the 170 measurements and called the SageMaker endpoint through Boto3. The `localhost` URL in the screenshots identifies the gateway. **SageMaker ran the model.**

## Endpoint examples

Both examples come from the held-out test set. The deployed model returned HTTP 200 for each request and matched the local model's label, score and threshold.

| Known fault | Full JSON input | Score | Predicted label |
| --- | --- | ---: | --- |
| APS | [aps-fault.json](examples/aps-fault.json) | 0.925891 | `1` · APS |
| Other component | [non-aps-fault.json](examples/non-aps-fault.json) | 0.0000295 | `0` · Non-APS |

The model returns `1` when the score reaches or exceeds the selected threshold. The score is uncalibrated, so it should not be read as a probability.

Start the gateway with either the [local model](#run-locally) or an [AWS endpoint](#run-on-aws). Run the commands below from the repository root in a second terminal. To use [Swagger UI](http://localhost:8000/docs), open **POST /predict**, select **Try it out**, paste a full JSON input from the table and select **Execute**.

### APS fault detected

```bash
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/aps-fault.json
```

**Response · HTTP 200**

```json
{
  "label": 1,
  "score": 0.9258907437324524,
  "threshold": 0.011728395707905293
}
```

<details>
<summary>View the APS request and response in Swagger UI</summary>

![Swagger UI showing the start of the APS record in the POST /predict request body](docs/images/swaggerp1.png)

![Swagger UI showing HTTP 200 and label 1 for an APS fault](docs/images/swaggerp2.png)

</details>

### Fault unrelated to the APS

```bash
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/non-aps-fault.json
```

**Response · HTTP 200**

```json
{
  "label": 0,
  "score": 0.000029501166864065453,
  "threshold": 0.011728395707905293
}
```

<details>
<summary>View the non-APS response in Swagger UI</summary>

![Swagger UI showing HTTP 200 and label 0 for a fault unrelated to the APS](docs/images/secondresponse.png)

</details>

For a custom request, use `GET /features` to retrieve all 170 names. Include every key in the `features` object, use `null` for missing values and supply at least one numeric measurement.

## Run locally

Use Python 3.12 on Linux x86-64 with `libgomp1`. The first run downloads the UCI dataset. Local training, inference and pipeline compilation require no AWS credentials.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m vehicle_failure.training.run_local
python -m pytest -q
python -m vehicle_failure.aws.pipeline compile > out/pipeline.json
LOCAL_MODEL_DIR=out/model python -m uvicorn vehicle_failure.serving.api:app --port 8000
```

Leave the server running and try the [two endpoint examples](#endpoint-examples) in another terminal. With `LOCAL_MODEL_DIR` set, FastAPI loads the model from disk and makes no calls to SageMaker.

## Code guide

Start with [run_local.py](vehicle_failure/training/run_local.py) to follow one training run from the raw ZIP to the evaluation report. For a prediction request, start with [api.py](vehicle_failure/serving/api.py).

| Task | Files |
| --- | --- |
| Download, validate and split the data | [dataset.py](vehicle_failure/training/dataset.py) |
| Train XGBoost and choose an alert threshold | [train_model.py](vehicle_failure/training/train_model.py) and [metrics.py](vehicle_failure/training/metrics.py) |
| Evaluate the selected model on the test set | [evaluate_model.py](vehicle_failure/training/evaluate_model.py) |
| Read the model and save reports | [model_files.py](vehicle_failure/model_files.py) |
| Validate prediction requests | [api.py](vehicle_failure/serving/api.py) and [feature_names.json](vehicle_failure/serving/feature_names.json) |
| Connect SageMaker jobs and define their inputs and outputs | [pipeline.py](vehicle_failure/aws/pipeline.py) and [pipeline_steps.py](vehicle_failure/aws/pipeline_steps.py) |
| Run the optional local SQS worker | [callback_pipeline.py](vehicle_failure/aws/callback_pipeline.py) |
| Deploy or remove an endpoint | [manage_endpoint.py](vehicle_failure/aws/manage_endpoint.py) |
| Build and publish the image | [Dockerfile](Dockerfile), [sagemaker_entrypoint.py](scripts/sagemaker_entrypoint.py) and [publish_to_ecr.sh](scripts/publish_to_ecr.sh) |

Docker installs the entry point as `/app/ml.py` so older SageMaker job definitions can still call it. It dispatches each command to the training or serving package.

Run commands from the repository root. [tests/](tests/) groups tests by task. [infra/](infra/) contains IAM policies, the callback stack and a model registration definition. [examples/](examples/) contains sample API requests.

Local runs download the archive into `data/` and write the model, splits and reports to `out/`. Git ignores both directories. [results/](results/) holds the saved local and SageMaker evaluations for comparison.

## Run on AWS

The default workflow uses SageMaker Processing for preprocessing and evaluation, and SageMaker Training for tuning. The alternatives below support accounts with limited compute quotas.

**Cost notice.** Publishing images, running jobs, storing artifacts and hosting endpoints can incur charges. Review [SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/) before running live commands. Delete test endpoints when finished.

<details>
<summary>1. Check regional compute quotas</summary>

In [Service Quotas](https://console.aws.amazon.com/servicequotas/home), select a region, open AWS services → Amazon SageMaker AI and read the **applied account-level quota**. The default pipeline needs one instance for each of the first two rows in the same region. Hosting is a later step.

| Search for this quota | Stage |
| --- | --- |
| ml.m5.large for processing job usage | Preprocess and evaluate, sequentially |
| ml.m5.xlarge for training job usage | Tune and train |
| ml.m5.xlarge for endpoint usage | Optional live endpoint |

The read-only checker uses the values in [config.py](vehicle_failure/aws/config.py). Use credentials for the account where you plan to run. The first command scans enabled regions. The second lists positive quotas for alternative instance types in specific regions, including types that may need a different image or have higher costs.

```bash
source .venv/bin/activate
python -m vehicle_failure.aws.check_quotas
python -m vehicle_failure.aws.check_quotas us-east-1 us-west-2 us-east-2 --alternatives
```

The checker needs `servicequotas:ListServiceQuotas` and, for autodiscovery, `ec2:DescribeRegions`. See [the read-only policy](infra/iam/QuotaReader.json). If your console identity has those permissions, [upload](https://docs.aws.amazon.com/cloudshell/latest/userguide/getting-started.html) `out/check_quotas.pyz` in CloudShell and run `python3 check_quotas.pyz`. To regenerate that portable file locally, run the following from the project root.

```bash
mkdir -p out
python - <<'PY'
from zipfile import ZipFile
with ZipFile("out/check_quotas.pyz", "w") as archive:
    archive.write("vehicle_failure/aws/check_quotas.py", "__main__.py")
    for path in ("vehicle_failure/__init__.py", "vehicle_failure/aws/__init__.py", "vehicle_failure/aws/config.py"):
        archive.write(path)
PY
```

`?` means the applied value was unavailable. A positive limit still requires unused quota and available capacity. Before moving regions, prepare a bucket, ECR image, pipeline and model group there. Update the Ohio-specific resource ARNs and region conditions in the project policies. The IAM role itself is account-wide. Keep existing resources until the new run is verified.

</details>

<details>
<summary>2. Publish the image and run the managed pipeline</summary>

Set `AWS_DEFAULT_REGION` to your AWS project region (for example, `us-east-2` for Ohio) before publishing, running the pipeline or starting the AWS gateway. The pipeline reads this required variable through [config.py](vehicle_failure/aws/config.py). Deployment and cleanup use the package ARN’s region.

| Stage | Instance | Count per job or endpoint |
| --- | --- | --- |
| Preprocessing and evaluation | `ml.m5.large` | 1 |
| Training | `ml.m5.xlarge` | 1 |
| Real-time inference | `ml.m5.xlarge` | 1 |

Use a dedicated AWS account or project namespace. The scripts upsert the ScaniaAPS pipeline and reuse its model group. Use an existing private S3 bucket, AWS CLI credentials, Docker with BuildKit, and a SageMaker execution role in the same region. The caller needs permissions for ECR publishing, S3 upload, pipeline and registry management, hosting and passing the role. Allow the role to be assumed by SageMaker, run processing and training jobs, pass the job role, access the bucket prefix, pull the image, write logs and register packages. Grant the gateway identity sagemaker:InvokeEndpoint for the target endpoint.

```bash
source .venv/bin/activate
export AWS_DEFAULT_REGION=us-east-2
export AWS_REGION="$AWS_DEFAULT_REGION"
export BUCKET=your-existing-bucket
export ROLE_ARN=arn:aws:iam::123456789012:role/YourSageMakerRole
IMAGE_URI=$(bash scripts/publish_to_ecr.sh) && export IMAGE_URI && python -m vehicle_failure.aws.pipeline run
```

The image includes the same Python jobs and inference handlers used locally. The runner uploads the verified ZIP to the vehicle-failure/raw prefix, processes three splits, tunes XGBoost inside one SageMaker training job, evaluates the saved model in a separate processing job and registers a pending version with its metrics. Each run stores reports under vehicle-failure/<execution-id>/report/. The runner waits and prints the execution ARN and step metadata. The SDK is pinned to v2 for its workflow API.

</details>

<details>
<summary>3. Deploy an approved model, test it and remove the endpoint</summary>

Review evaluation.json and the version in SageMaker Model Registry. Approve only a version you intend to deploy. Copy its package ARN from the registration step. The following example uses version 2. Replace the account, region and version.

```bash
export PACKAGE=arn:aws:sagemaker:us-east-2:123456789012:model-package/ScaniaAPS/2
python -m vehicle_failure.aws.manage_endpoint deploy "$PACKAGE"
```

Stop the local server if it is running. Set the region to match the endpoint and use the `ENDPOINT_NAME` export printed by the deployment script. Clear `LOCAL_MODEL_DIR` because it takes precedence over the endpoint.

```bash
unset LOCAL_MODEL_DIR
export AWS_DEFAULT_REGION=us-east-2
export ENDPOINT_NAME=scania-aps-v2
python -m uvicorn vehicle_failure.serving.api:app --port 8000
```

Run both [endpoint examples](#endpoint-examples) from a second terminal. Keep the gateway on localhost unless it is protected by authentication and TLS.

### Remove the demo endpoint

Stop the gateway and run the cleanup command in the shell where you exported `PACKAGE`.

```bash
python -m vehicle_failure.aws.manage_endpoint cleanup "$PACKAGE"
```

This removes the endpoint, endpoint configuration and SageMaker model named `scania-aps-v<version>`. Check hosting resources after failed deployments as well. The pipeline, registry versions, logs, S3 objects and ECR images remain for reproducibility and may incur storage costs.

</details>

<details>
<summary>Alternative A · Run all compute stages as Processing jobs</summary>

With one available `ml.t3.medium` **processing** instance, SageMaker can run all three compute steps sequentially. The second step runs the existing image's XGBoost tuning and fitting code through a [custom Processing entry point](https://docs.aws.amazon.com/sagemaker/latest/dg/byoc-run-image.html). It saves `artifact/model.tar.gz` under the execution prefix in S3. Evaluation and model registration use that same archive. Studio shows three Processing jobs and a RegisterModel step. There is no SageMaker Training job, SQS queue, local worker or endpoint in this mode.

Preview with `python -m vehicle_failure.aws.pipeline compile --processing-only ml.t3.medium` using offline example values. For the Ohio example, replace the bucket, role and image tag with your own values. The following **live** command uploads the ZIP, creates the ScaniaAPS model group if needed, creates or updates the **ScaniaAPS** pipeline and starts a run. The quota is an instance limit. Processing time and storage can incur charges. Check the active account before running.

```bash
source .venv/bin/activate
export AWS_DEFAULT_REGION=us-east-2 AWS_REGION=us-east-2
export BUCKET=your-existing-bucket
account=$(aws sts get-caller-identity --query Account --output text)
export ROLE_ARN="arn:aws:iam::${account}:role/VehicleFailureSageMakerRole"
export IMAGE_URI="${account}.dkr.ecr.us-east-2.amazonaws.com/scania-aps:YOUR_IMAGE_TAG"
python -m vehicle_failure.aws.pipeline run --processing-only ml.t3.medium
```

Save the execution ARN and check the steps under **ScaniaAPS** in Studio. The model version stays pending manual approval. Hosting has separate quotas. Omitting `--processing-only` restores the original Processing and Training instance choices on the next upsert.

</details>

<details>
<summary>Alternative B · Use SageMaker callbacks with a local worker</summary>

If no region has the managed compute quotas, [SageMaker callback steps](https://docs.aws.amazon.com/sagemaker/latest/dg/build-and-manage-steps-types.html#step-type-callback) allow SageMaker to run a separate pipeline called `scania-aps-callbacks`. Its three callbacks use SQS to ask one worker on your machine to run preprocessing, training and evaluation. SageMaker then runs a native RegisterModel step for the ScaniaAPS group with pending manual approval. This requires access to Pipelines and Model Registry. It launches no managed processing jobs, training jobs or endpoints. S3, ECR, SQS and data transfer may incur charges.

Compile the definition offline with `python -m vehicle_failure.aws.callback_pipeline compile`. It uses example account values. For a live run use the existing project role, bucket and image in Ohio. Check that the operator and execution role have the base permissions in [VehicleProjectOperator](infra/iam/VehicleProjectOperator.json) and [VehicleProjectExecution](infra/iam/VehicleProjectExecution.json). The [callback stack](infra/cloudformation/CallbackStack.yml) adds a dedicated encrypted queue, a queue policy allowing the role to send messages, and a scoped inline policy for the operator. Review the defaults for the user, role and bucket first. An administrator with CloudFormation, SQS and IAM access can deploy the stack once in the project account.

```bash
aws cloudformation deploy --region us-east-2 --stack-name scania-aps-callbacks \
  --template-file infra/cloudformation/CallbackStack.yml --capabilities CAPABILITY_NAMED_IAM
```

The following uses the existing project ZIP at `vehicle-failure/raw/aps.zip` and the previously published inference image. Replace the example bucket, role and image tag before running as the project operator.

```bash
source .venv/bin/activate
export AWS_DEFAULT_REGION=us-east-2 AWS_REGION=us-east-2
export BUCKET=your-existing-bucket
account=$(aws sts get-caller-identity --query Account --output text)
export ROLE_ARN="arn:aws:iam::${account}:role/VehicleFailureSageMakerRole"
export IMAGE_URI="${account}.dkr.ecr.us-east-2.amazonaws.com/scania-aps:YOUR_IMAGE_TAG"
python -m vehicle_failure.aws.callback_pipeline run
```

Keep the worker running and save the execution ARN it prints. In SageMaker Studio open Pipelines → scania-aps-callbacks and select that execution. Use one worker per execution. If disconnected, run `python -m vehicle_failure.aws.callback_pipeline resume "$EXECUTION_ARN"` with the saved ARN and the same environment and working directory. Interrupted messages may take 15 minutes to reappear. Keep the worker available when stopping an execution so it can acknowledge any pending callback.

The worker keeps splits and the model under `out/callbacks/<execution-id>/` and uploads the model archive and reports under `vehicle-failure/callbacks/<execution-id>/` in S3. Use `LOCAL_MODEL_DIR=out/callbacks/<execution-id>/model python -m uvicorn vehicle_failure.serving.api:app --port 8000` after substituting the ID. Test with the corresponding `report/example.json`. Save the execution ARN and registered package ARN after a successful AWS run.

</details>
