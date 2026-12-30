# Run on AWS

Install the [Python dependencies](../README.md#run-locally) and run these commands from the repository root. You can skip local training.

The default pipeline uses SageMaker Processing to prepare the data and evaluate the model. SageMaker Training runs all six XGBoost trials. If your account has limited quotas, see the two alternatives below.

AWS charges may apply for jobs, storage and hosting. Check [SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/) and [delete the endpoint](#remove-the-demo-endpoint) when you finish testing.
## 1. Check regional compute quotas

In [Service Quotas](https://console.aws.amazon.com/servicequotas/home), select a region, open AWS services → Amazon SageMaker AI and read the **applied account-level quota**. The default pipeline needs one instance for each of the first two rows in the same region. Hosting is a later step.

| Search for this quota | Stage |
| --- | --- |
| ml.m5.large for processing job usage | Preprocess and evaluate, sequentially |
| ml.m5.xlarge for training job usage | Tune and train |
| ml.m5.xlarge for endpoint usage | Optional live endpoint |

The read-only checker uses the values in [config.py](../vehicle_failure/aws/config.py). Use credentials for the account where you plan to run. The first command scans enabled regions. The second lists positive quotas for alternative instance types in specific regions, including types that may need a different image or have higher costs.

```bash
source .venv/bin/activate
python -m vehicle_failure.aws.check_quotas
python -m vehicle_failure.aws.check_quotas us-east-1 us-west-2 us-east-2 --alternatives
```

The checker needs `servicequotas:ListServiceQuotas` and, for autodiscovery, `ec2:DescribeRegions`. See [the read-only policy](../infra/iam/QuotaReader.json). If your console identity has those permissions, [upload](https://docs.aws.amazon.com/cloudshell/latest/userguide/getting-started.html) `out/check_quotas.pyz` in CloudShell and run `python3 check_quotas.pyz`. To regenerate that portable file locally, run the following from the project root.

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

## 2. Publish the image and run the managed pipeline

Set `AWS_DEFAULT_REGION` to your project region. The examples use Ohio (`us-east-2`). Deployment and cleanup use the region in the model package ARN.

The script creates or updates the `ScaniaAPS` pipeline and reuses its model group. Check your AWS account before running it. You’ll need Docker with BuildKit, AWS CLI credentials, a private S3 bucket in your region and a SageMaker execution role.

- Your AWS identity needs permission to publish to ECR, upload to S3, manage pipelines, model packages and endpoints, and pass the role.
- SageMaker must be able to assume the role. The role needs permission to run jobs, pass the job role, access the S3 prefix, pull the image, write logs and register models.
- The FastAPI gateway needs `sagemaker:InvokeEndpoint` on the endpoint.

Replace the bucket and role below with your own.

```bash
source .venv/bin/activate
export AWS_DEFAULT_REGION=us-east-2
export AWS_REGION="$AWS_DEFAULT_REGION"
export BUCKET=your-existing-bucket
export ROLE_ARN=arn:aws:iam::123456789012:role/YourSageMakerRole
IMAGE_URI=$(bash scripts/publish_to_ecr.sh) && export IMAGE_URI && python -m vehicle_failure.aws.pipeline run
```

The runner uploads the dataset to `vehicle-failure/raw/` in S3 and waits for the pipeline to finish. It prints the execution ARN and step details. Look for the report under `vehicle-failure/<execution-id>/report/`. The new model version stays pending until you approve it.

## 3. Deploy an approved model, test it and remove the endpoint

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

Run both [endpoint examples](../README.md#endpoint-examples) from a second terminal. Keep the gateway on localhost unless it is protected by authentication and TLS.

### Remove the demo endpoint

Stop the gateway and run the cleanup command in the shell where you exported `PACKAGE`.

```bash
python -m vehicle_failure.aws.manage_endpoint cleanup "$PACKAGE"
```

This removes the endpoint, endpoint configuration and SageMaker model named `scania-aps-v<version>`. Check hosting resources after failed deployments as well. The pipeline, registry versions, logs, S3 objects and ECR images remain for reproducibility and may incur storage costs.

## Alternative A — Run all compute stages as Processing jobs

If you have one `ml.t3.medium` Processing instance available, you can run preprocessing, training and evaluation in sequence. Training uses a [custom entry point](https://docs.aws.amazon.com/sagemaker/latest/dg/byoc-run-image.html) and saves `artifact/model.tar.gz` in S3. Evaluation and registration use that archive.

Preview the pipeline offline with `python -m vehicle_failure.aws.pipeline compile --processing-only ml.t3.medium`.

The commands below update and start the `ScaniaAPS` pipeline. Replace the bucket, role and image tag first.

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

## Alternative B — Use SageMaker callbacks with a local worker

If you have no Processing or Training quota, run those steps on your machine. The `scania-aps-callbacks` pipeline sends tasks to a local worker through SQS using [SageMaker callbacks](https://docs.aws.amazon.com/sagemaker/latest/dg/build-and-manage-steps-types.html#step-type-callback). SageMaker registers the model for manual approval. S3, ECR, SQS and data transfer may incur charges.

Preview the pipeline offline with `python -m vehicle_failure.aws.callback_pipeline compile`.

Check the [operator](../infra/iam/VehicleProjectOperator.json) and [execution role](../infra/iam/VehicleProjectExecution.json) permissions. Review the user, role and bucket in the [CloudFormation template](../infra/cloudformation/CallbackStack.yml). An administrator can deploy it once to create the encrypted queue and grant access.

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
