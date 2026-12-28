"""Compile offline or submit a SageMaker Pipeline."""
import argparse
import contextlib
import sys
import json
import os

from config import INSTANCE, NAME, PREFIX, settings
from ml import download


def build(region, role, bucket, image, offline=False):
    import boto3
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput
    from sagemaker.model import Model
    from sagemaker.model_metrics import MetricsSource, ModelMetrics
    from sagemaker.processing import Processor, ProcessingInput, ProcessingOutput
    from sagemaker.workflow.execution_variables import ExecutionVariables
    from sagemaker.workflow.functions import Join
    from sagemaker.workflow.model_step import ModelStep
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.pipeline_context import PipelineSession
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    credentials = dict(aws_access_key_id="offline", aws_secret_access_key="offline") if offline else {}
    session = PipelineSession(boto_session=boto3.Session(region_name=region, **credentials),
                              default_bucket=bucket)
    root = f"s3://{bucket}/{PREFIX}"
    raw = f"{root}/raw/aps.zip"

    def location(*parts):
        return Join(on="/", values=[root, ExecutionVariables.PIPELINE_EXECUTION_ID, *parts])

    common = dict(image_uri=image, role=role, sagemaker_session=session)
    compute = dict(**common, instance_type=INSTANCE, instance_count=1)
    processor = Processor(**compute, entrypoint=["python", "/app/ml.py"], max_runtime_in_seconds=1800)
    base = "/opt/ml/processing/"

    def output(name):
        return ProcessingOutput(output_name=name, source=base+name, destination=location(name))

    prep = ProcessingStep(name="Preprocess", step_args=processor.run(
        inputs=[ProcessingInput(source=raw, destination=base+"raw")],
        outputs=[output(n) for n in ("train", "validation", "test")],
        arguments=["preprocess"]))

    def split(name):
        return prep.properties.ProcessingOutputConfig.Outputs[name].S3Output.S3Uri

    trainer = Estimator(**compute, output_path=root+"/models", max_run=3600,
                        disable_profiler=True, debugger_hook_config=False)
    training = TrainingStep(name="TuneAndTrain", step_args=trainer.fit(
        inputs={n: TrainingInput(s3_data=split(n)) for n in ("train", "validation")}))
    artifact = training.properties.ModelArtifacts.S3ModelArtifacts
    evaluation = ProcessingStep(name="Evaluate", step_args=processor.run(
        inputs=[ProcessingInput(source=artifact, destination=base+"artifact"),
                ProcessingInput(source=split("test"), destination=base+"test")],
        outputs=[output("report")], arguments=["evaluate"]))
    report = evaluation.properties.ProcessingOutputConfig.Outputs["report"].S3Output.S3Uri
    metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=Join(on="/", values=[report, "evaluation.json"]), content_type="application/json"))
    model = Model(**common, model_data=artifact)
    register = ModelStep(name="Register", step_args=model.register(
        content_types=["application/json"], response_types=["application/json"],
        inference_instances=[INSTANCE], transform_instances=[INSTANCE],
        model_package_group_name=NAME, approval_status="PendingManualApproval",
        model_metrics=metrics))
    return Pipeline(name=NAME, steps=[prep, training, evaluation, register], sagemaker_session=session)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["compile", "run"])
    if parser.parse_args().action == "compile":
        os.environ["SAGEMAKER_DISABLE_TELEMETRY"] = "true"
        account = "123456789012"
        with contextlib.redirect_stdout(sys.stderr):
            pipeline = build("us-east-1", f"arn:aws:iam::{account}:role/example",
                             "example-aps-bucket", f"{account}.dkr.ecr.us-east-1.amazonaws.com/aps:v1", True)
        print(json.dumps(json.loads(pipeline.definition()), indent=2))
    else:
        region, role, bucket, image = settings()
        pipeline = build(region, role, bucket, image)
        session = pipeline.sagemaker_session
        session.boto_session.client("s3").upload_file(str(download()), bucket, f"{PREFIX}/raw/aps.zip")
        client = session.sagemaker_client
        groups = client.get_paginator("list_model_package_groups").paginate(NameContains=NAME)
        if not any(g["ModelPackageGroupName"] == NAME for page in groups
                   for g in page["ModelPackageGroupSummaryList"]):
            client.create_model_package_group(ModelPackageGroupName=NAME)
        pipeline.upsert(role_arn=role)
        execution = pipeline.start()
        print(execution.arn, flush=True)
        execution.wait(delay=30, max_attempts=300)
        for step in execution.list_steps():
            print(step["StepName"], step["Metadata"])
