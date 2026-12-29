"""Run the Scania workflow in SageMaker Pipelines with a single local SQS worker."""
import argparse
import contextlib
import json
import os
import re
import sys
import tarfile
from pathlib import Path

from vehicle_failure.training.dataset import SHA, preprocess
from vehicle_failure.training.train_model import train
from vehicle_failure.training.evaluate_model import evaluate
from vehicle_failure.aws.config import PREFIX, settings
from vehicle_failure.aws.pipeline import ensure_group, pipeline_session
from vehicle_failure.aws.pipeline_steps import registration

NAME = "scania-aps-callbacks"
RAW_KEY = f"{PREFIX}/raw/aps.zip"
OUTPUTS = {"Preprocess": "DatasetSHA256", "TuneAndTrain": "ModelUri", "Evaluate": "ReportUri"}


def build(session, role, image, queue_url):
    from sagemaker.workflow.callback_step import CallbackOutput, CallbackStep
    from sagemaker.workflow.pipeline import Pipeline

    steps = []
    for name, output in OUTPUTS.items():
        steps.append(CallbackStep(
            name=name, sqs_queue_url=queue_url, inputs={"stage": name},
            outputs=[CallbackOutput(output)], depends_on=steps[-1:]))
    _, training, evaluation = steps
    common = dict(image_uri=image, role=role, sagemaker_session=session)
    register = registration(common, training.properties.Outputs["ModelUri"],
                            evaluation.properties.Outputs["ReportUri"])
    return Pipeline(name=NAME, steps=[*steps, register], sagemaker_session=session,
                    pipeline_experiment_config=None)


def run_stage(stage, run_id, bucket, s3):
    # The same worker keeps the large intermediate splits on disk between callbacks.
    work = Path("out") / "callbacks" / run_id
    work.mkdir(parents=True, exist_ok=True)
    prefix = f"{PREFIX}/callbacks/{run_id}"
    model = work / "model"
    if stage == "Preprocess":
        archive = work / "aps.zip"
        s3.download_file(bucket, RAW_KEY, str(archive))
        preprocess(archive, work)  # verifies the UCI checksum before reading
        return SHA
    if stage == "TuneAndTrain":
        train(work, model)
        archive = work / "model.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for name in ("model.ubj", "metadata.json"):
                bundle.add(model / name, arcname=name)
        s3.upload_file(str(archive), bucket, f"{prefix}/model.tar.gz")
        return f"s3://{bucket}/{prefix}/model.tar.gz"
    if stage == "Evaluate":
        report = work / "report"
        evaluate(work / "test", model, report)
        for name in ("evaluation.json", "example.json"):
            s3.upload_file(str(report / name), bucket, f"{prefix}/report/{name}")
        return f"s3://{bucket}/{prefix}/report"
    raise ValueError("Unknown callback step")


def handle(message, arn, queue_url, bucket, sm, sqs, s3):
    receipt = dict(QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"])
    body = json.loads(message["Body"])
    if body.get("pipelineExecutionArn") != arn:
        # Never acknowledge another execution's work.
        sqs.change_message_visibility(**receipt, VisibilityTimeout=10)
        return
    token = body["token"]
    stage = body["arguments"]["stage"]
    # Check the active step before dispatching. SQS may redeliver a completed task.
    steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"]
    step = next((s for s in steps if s["StepName"] == stage and
                 s.get("Metadata", {}).get("Callback", {}).get("CallbackToken") == token), None)
    if not step or stage not in OUTPUTS:
        sqs.change_message_visibility(**receipt, VisibilityTimeout=10)
        return
    if step["StepStatus"] in {"Succeeded", "Failed", "Stopped"}:
        sqs.delete_message(**receipt)
        return
    if body.get("status") == "Stopping" or step["StepStatus"] == "Stopping":
        sm.send_pipeline_execution_step_failure(CallbackToken=token, FailureReason="Run stopped")
    else:
        print(f"Running {stage}", flush=True)
        try:
            value = run_stage(stage, arn.rsplit("/", 1)[1], bucket, s3)
        except Exception as error:
            sm.send_pipeline_execution_step_failure(
                CallbackToken=token, FailureReason=f"{stage} failed: {type(error).__name__}")
            sqs.delete_message(**receipt)
            raise
        sm.send_pipeline_execution_step_success(
            CallbackToken=token, OutputParameters=[{"Name": OUTPUTS[stage], "Value": value}])
    sqs.delete_message(**receipt)


def work(arn, queue_url, bucket, sm, sqs, s3):
    print(arn, flush=True)
    while True:
        info = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
        status = info["PipelineExecutionStatus"]
        if status == "Succeeded":
            for step in sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"]:
                print(step["StepName"], step["StepStatus"],
                      step.get("Metadata", {}).get("RegisterModel", {}).get("Arn", ""))
            return
        if status in {"Failed", "Stopped", "CompletedWithFailures"}:
            raise RuntimeError(info.get("FailureReason", status))
        batch = sqs.receive_message(QueueUrl=queue_url, WaitTimeSeconds=10,
                                    MaxNumberOfMessages=1, VisibilityTimeout=900)
        for message in batch.get("Messages", []):
            handle(message, arn, queue_url, bucket, sm, sqs, s3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compile", "run", "resume"])
    parser.add_argument("execution_arn", nargs="?")
    args = parser.parse_args()
    if bool(args.execution_arn) != (args.action == "resume"):
        parser.error("Supply an execution ARN only with resume")
    if args.action == "compile":
        os.environ["SAGEMAKER_DISABLE_TELEMETRY"] = "true"
        with contextlib.redirect_stdout(sys.stderr):
            session = pipeline_session("us-east-2", "example-aps-bucket", offline=True)
            pipeline = build(session, "arn:aws:iam::123456789012:role/example",
                             "123456789012.dkr.ecr.us-east-2.amazonaws.com/aps:v1",
                             f"https://sqs.us-east-2.amazonaws.com/123456789012/{NAME}")
            definition = json.loads(pipeline.definition())
        print(json.dumps(definition, indent=2))
        return

    region, role, bucket, image = settings()
    session = pipeline_session(region, bucket)
    sm = session.sagemaker_client
    sqs = session.boto_session.client("sqs")
    s3 = session.boto_session.client("s3")
    queue_url = sqs.get_queue_url(QueueName=NAME)["QueueUrl"]
    arn = args.execution_arn
    if args.action == "run":
        s3.head_object(Bucket=bucket, Key=RAW_KEY)
        pipeline = build(session, role, image, queue_url)
        ensure_group(sm)
        pipeline.upsert(role_arn=role)
        arn = pipeline.start().arn
    elif not re.fullmatch(rf"arn:aws:sagemaker:{re.escape(region)}:\d{{12}}:pipeline/{NAME}/execution/[\w-]+", arn):
        parser.error(f"Expected a {NAME} execution ARN in {region}")
    work(arn, queue_url, bucket, sm, sqs, s3)


if __name__ == "__main__":
    main()
