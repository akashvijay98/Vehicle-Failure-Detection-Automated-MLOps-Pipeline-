import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from vehicle_failure.aws import callback_pipeline as pipeline

ARN = "arn:aws:sagemaker:us-east-2:123456789012:pipeline/scania-aps-callbacks/execution/abc"


def test_callback_definition():
    definition = subprocess.check_output(
        [sys.executable, "-m", "vehicle_failure.aws.callback_pipeline", "compile"], text=True)
    steps = json.loads(definition)["Steps"]
    assert [s["Type"] for s in steps] == ["Callback"] * 3 + ["RegisterModel"]
    for i, step in enumerate(steps[:3]):
        assert step["SqsQueueUrl"].endswith("/" + pipeline.NAME)
        assert step["Arguments"] == {"stage": step["Name"]}
        assert step["OutputParameters"][0]["OutputName"] == pipeline.OUTPUTS[step["Name"]]
        if i:
            assert step["DependsOn"] == [steps[i-1]["Name"]]
    registration = steps[-1]["Arguments"]
    assert registration["ModelApprovalStatus"] == "PendingManualApproval"
    container, = registration["InferenceSpecification"]["Containers"]
    assert container["ModelDataUrl"]["Get"] == "Steps.TuneAndTrain.OutputParameters['ModelUri']"
    metrics = registration["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]
    assert metrics["Std:Join"]["Values"] == [
        {"Get": "Steps.Evaluate.OutputParameters['ReportUri']"}, "evaluation.json"]


@pytest.mark.parametrize("case", ["success", "failure", "stopping", "foreign", "duplicate", "bad_token"])
def test_callback_delivery(case, monkeypatch):
    sm, sqs, s3 = Mock(), Mock(), Mock()
    arn = ARN
    token = "A012345678"
    body = dict(pipelineExecutionArn=arn + "d" if case == "foreign" else arn,
                token=token, arguments={"stage": "Preprocess"},
                status="Stopping" if case == "stopping" else "Executing")
    message = dict(Body=json.dumps(body), ReceiptHandle="receipt")
    step = dict(StepName="Preprocess", StepStatus="Succeeded" if case == "duplicate" else "Executing",
                Metadata={"Callback": {"CallbackToken": "B012345678" if case == "bad_token" else token}})
    sm.list_pipeline_execution_steps.return_value = {"PipelineExecutionSteps": [step]}
    run = Mock(return_value="checksum")
    monkeypatch.setattr(pipeline, "run_stage", run)
    if case == "failure":
        run.side_effect = ValueError("invalid data")
        with pytest.raises(ValueError):
            pipeline.handle(message, arn, "queue", "bucket", sm, sqs, s3)
    else:
        pipeline.handle(message, arn, "queue", "bucket", sm, sqs, s3)
    if case in {"foreign", "bad_token"}:
        sqs.delete_message.assert_not_called()
        sqs.change_message_visibility.assert_called_once()
    else:
        sqs.delete_message.assert_called_once_with(QueueUrl="queue", ReceiptHandle="receipt")
    if case == "success":
        run.assert_called_once_with("Preprocess", "abc", "bucket", s3)
        sm.send_pipeline_execution_step_success.assert_called_once_with(
            CallbackToken=token, OutputParameters=[dict(Name="DatasetSHA256", Value="checksum")])
    else:
        sm.send_pipeline_execution_step_success.assert_not_called()
    if case in {"stopping", "failure"}:
        sm.send_pipeline_execution_step_failure.assert_called_once()
    else:
        sm.send_pipeline_execution_step_failure.assert_not_called()
    if case not in {"success", "failure"}:
        run.assert_not_called()


def test_no_ack_when_sagemaker_is_unreachable(monkeypatch):
    sm, sqs = Mock(), Mock()
    sm.list_pipeline_execution_steps.return_value = {"PipelineExecutionSteps": [
        dict(StepName="Evaluate", StepStatus="Executing", Metadata={"Callback": {"CallbackToken": "token"}})]}
    sm.send_pipeline_execution_step_success.side_effect = ConnectionError()
    monkeypatch.setattr(pipeline, "run_stage", Mock(return_value="s3://bucket/report"))
    body = dict(pipelineExecutionArn=ARN, token="token", arguments={"stage": "Evaluate"})
    with pytest.raises(ConnectionError):
        pipeline.handle(dict(Body=json.dumps(body), ReceiptHandle="r"), ARN, "q", "b", sm, sqs, Mock())
    sqs.delete_message.assert_not_called()
