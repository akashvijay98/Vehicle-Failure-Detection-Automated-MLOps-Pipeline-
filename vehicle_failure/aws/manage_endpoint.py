"""Deploy one reviewed ScaniaAPS package or remove its serving resources."""
import argparse
import os
import re

import boto3

from vehicle_failure.aws.config import INFERENCE_INSTANCE, NAME


def deploy(client, package, name, role):
    info = client.describe_model_package(ModelPackageName=package)
    if info["ModelApprovalStatus"] != "Approved" or info["ModelPackageStatus"] != "Completed":
        raise ValueError("Review metrics and approve the completed package in Model Registry first")
    client.create_model(ModelName=name, ExecutionRoleArn=role,
                        PrimaryContainer={"ModelPackageName": package})
    client.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[
        dict(VariantName="AllTraffic", ModelName=name, InitialInstanceCount=1,
             InstanceType=INFERENCE_INSTANCE, InitialVariantWeight=1.0)])
    client.create_endpoint(EndpointName=name, EndpointConfigName=name)
    client.get_waiter("endpoint_in_service").wait(EndpointName=name)
    print(f"export ENDPOINT_NAME={name}")


def cleanup(client, name):
    for resource in ("endpoint", "endpoint_config", "model"):
        key = {"endpoint": "EndpointName", "endpoint_config": "EndpointConfigName",
               "model": "ModelName"}[resource]
        try:
            getattr(client, "delete_"+resource)(**{key: name})
        except client.exceptions.ClientError as exc:
            error = exc.response["Error"]
            if error["Code"] == "ValidationException" and "could not find" in error["Message"].lower():
                continue
            raise
        if resource == "endpoint":
            client.get_waiter("endpoint_deleted").wait(EndpointName=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["deploy", "cleanup"])
    parser.add_argument("package", help="Versioned model package ARN")
    args = parser.parse_args()
    match = re.fullmatch(rf"arn:aws:sagemaker:([\w-]+):(\d{{12}}):model-package/{NAME}/([1-9]\d*)",
                         args.package)
    if not match:
        parser.error("Expected a ScaniaAPS model package ARN")
    region, account, version = match.groups()
    if boto3.client("sts").get_caller_identity()["Account"] != account:
        parser.error("Switch to the package owner's AWS account")
    client = boto3.client("sagemaker", region_name=region)
    name = f"scania-aps-v{version}"
    if args.action == "deploy":
        deploy(client, args.package, name, os.environ["ROLE_ARN"])
    else:
        cleanup(client, name)
