"""Compile offline or submit a SageMaker Pipeline."""
import argparse
import contextlib
import json
import os
import sys

from vehicle_failure.aws.config import NAME, PREFIX, PROCESSING_INSTANCE, settings
from vehicle_failure.training.dataset import download
from vehicle_failure.aws.pipeline_steps import (
    evaluation_step,
    preprocessing_step,
    processing_job_config,
    processing_training_step,
    registration,
    training_step,
)


def pipeline_session(region, bucket, offline=False):
    """Create a session that records SageMaker jobs as pipeline steps."""
    import boto3
    from sagemaker.workflow.pipeline_context import PipelineSession

    if offline:
        # Example credentials keep compilation independent of local AWS credentials.
        aws_session = boto3.Session(
            region_name=region,
            aws_access_key_id="offline",
            aws_secret_access_key="offline",
        )
    else:
        aws_session = boto3.Session(region_name=region)

    return PipelineSession(boto_session=aws_session, default_bucket=bucket)


def ensure_group(client):
    """Create the model package group if it does not exist yet."""
    paginator = client.get_paginator("list_model_package_groups")
    for page in paginator.paginate(NameContains=NAME):
        for group in page["ModelPackageGroupSummaryList"]:
            if group["ModelPackageGroupName"] == NAME:
                return
    client.create_model_package_group(ModelPackageGroupName=NAME)


def build(region, role, bucket, image, offline=False, *, processing_only=None):
    """Connect each step to the S3 outputs of the previous steps."""
    from sagemaker.workflow.pipeline import Pipeline

    session = pipeline_session(region, bucket, offline)
    root = f"s3://{bucket}/{PREFIX}"
    common = {"image_uri": image, "role": role, "sagemaker_session": session}
    processor = processing_job_config(common, processing_only or PROCESSING_INSTANCE)

    preprocess = preprocessing_step(processor, root)
    # SageMaker resolves these URIs at execution time and infers step dependencies.
    outputs = preprocess.properties.ProcessingOutputConfig.Outputs
    train_data_uri = outputs["train"].S3Output.S3Uri
    validation_data_uri = outputs["validation"].S3Output.S3Uri
    test_data_uri = outputs["test"].S3Output.S3Uri

    if processing_only:
        training, model_uri = processing_training_step(
            common, root, train_data_uri, validation_data_uri, processing_only
        )
    else:
        training, model_uri = training_step(
            common, root, train_data_uri, validation_data_uri
        )

    evaluation, report_uri = evaluation_step(processor, root, model_uri, test_data_uri)
    register = registration(common, model_uri, report_uri)
    return Pipeline(
        name=NAME,
        steps=[preprocess, training, evaluation, register],
        sagemaker_session=session,
    )


def compile_pipeline(processing_only):
    """Print the pipeline definition using example AWS settings."""
    os.environ["SAGEMAKER_DISABLE_TELEMETRY"] = "true"
    account = "123456789012"
    # Keep SDK messages out of the JSON written to stdout.
    with contextlib.redirect_stdout(sys.stderr):
        pipeline = build(
            region="us-east-1",
            role=f"arn:aws:iam::{account}:role/example",
            bucket="example-aps-bucket",
            image=f"{account}.dkr.ecr.us-east-1.amazonaws.com/aps:v1",
            offline=True,
            processing_only=processing_only,
        )
    print(json.dumps(json.loads(pipeline.definition()), indent=2))


def run_pipeline(processing_only):
    """Upload the data, start the pipeline and wait for its results."""
    region, role, bucket, image = settings()
    pipeline = build(region, role, bucket, image, processing_only=processing_only)
    session = pipeline.sagemaker_session
    s3 = session.boto_session.client("s3")
    s3.upload_file(str(download()), bucket, f"{PREFIX}/raw/aps.zip")
    ensure_group(session.sagemaker_client)
    pipeline.upsert(role_arn=role)

    execution = pipeline.start()
    print(execution.arn, flush=True)
    execution.wait(delay=30, max_attempts=300)
    for step in execution.list_steps():
        print(step["StepName"], step["Metadata"])


def main():
    """Choose between offline compilation and an AWS execution."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["compile", "run"])
    parser.add_argument(
        "--processing-only",
        metavar="INSTANCE",
        help="Run preprocessing, XGBoost fitting and evaluation as Processing jobs "
             "on this instance type (for example ml.t3.medium)",
    )
    args = parser.parse_args()
    if args.action == "compile":
        compile_pipeline(args.processing_only)
    else:
        run_pipeline(args.processing_only)


if __name__ == "__main__":
    main()
