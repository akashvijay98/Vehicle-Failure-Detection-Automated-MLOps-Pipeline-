import json
import subprocess
import sys

from vehicle_failure.aws import config


def test_pipeline_compute():
    definition = subprocess.check_output(
        [sys.executable, "-m", "vehicle_failure.aws.pipeline", "compile"], text=True)
    steps = {step["Name"]: step["Arguments"] for step in json.loads(definition)["Steps"]}
    for name in ("Preprocess", "Evaluate"):
        resources = steps[name]["ProcessingResources"]["ClusterConfig"]
        assert resources["InstanceType"] == config.PROCESSING_INSTANCE
        assert resources["InstanceCount"] == 1
    training = steps["TuneAndTrain"]["ResourceConfig"]
    assert training["InstanceType"] == config.TRAINING_INSTANCE
    assert training["InstanceCount"] == 1
    registration, = (args for name, args in steps.items() if name.startswith("Register"))
    inference = registration["InferenceSpecification"]
    assert inference["SupportedRealtimeInferenceInstanceTypes"] == [config.INFERENCE_INSTANCE]
    assert inference["SupportedTransformInstanceTypes"] == [config.INFERENCE_INSTANCE]


def test_processing_only_pipeline():
    definition = subprocess.check_output(
        [sys.executable, "-m", "vehicle_failure.aws.pipeline", "compile", "--processing-only", "ml.t3.medium"], text=True)
    steps = json.loads(definition)["Steps"]
    assert [s["Type"] for s in steps] == ["Processing"] * 3 + ["RegisterModel"]
    for step in steps[:3]:
        cluster = step["Arguments"]["ProcessingResources"]["ClusterConfig"]
        assert cluster["InstanceType"] == "ml.t3.medium"
        assert cluster["InstanceCount"] == 1
    _, fit, evaluate, register = [s["Arguments"] for s in steps]
    assert [i["S3Input"]["LocalPath"] for i in fit["ProcessingInputs"]] == [
        "/opt/ml/processing/train", "/opt/ml/processing/validation"]
    artifact = register["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    assert artifact == evaluate["ProcessingInputs"][0]["S3Input"]["S3Uri"]
    assert artifact["Std:Join"]["Values"] == [
        {"Get": "Steps.TuneAndTrain.ProcessingOutputConfig.Outputs['artifact'].S3Output.S3Uri"},
        "model.tar.gz"]
    assert register["ModelApprovalStatus"] == "PendingManualApproval"
