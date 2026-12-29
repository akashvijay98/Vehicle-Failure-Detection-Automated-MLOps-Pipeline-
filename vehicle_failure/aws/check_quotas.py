"""Read the account's applied SageMaker quotas. Never starts jobs or requests increases."""
import argparse
import sys

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from vehicle_failure.aws.config import INFERENCE_INSTANCE, PROCESSING_INSTANCE, TRAINING_INSTANCE

STAGES = {
    "processing job": PROCESSING_INSTANCE,
    "training job": TRAINING_INSTANCE,
    "endpoint": INFERENCE_INSTANCE,
}


def read_quotas(client):
    quotas = {}
    pages = client.get_paginator("list_service_quotas").paginate(
        ServiceCode="sagemaker", QuotaAppliedAtLevel="ACCOUNT", PaginationConfig={"PageSize": 100})
    for page in pages:
        for quota in page["Quotas"]:
            if quota.get("Value") is not None:
                quotas[quota["QuotaName"]] = quota["Value"]
    return quotas


def summary(quotas):
    values = [quotas.get(f"{instance} for {stage} usage") for stage, instance in STAGES.items()]
    if 0 in values[:2]:
        verdict = "pipeline blocked"
    elif None in values[:2]:
        verdict = "pipeline unknown"
    elif values[2] is None:
        verdict = "pipeline OK, hosting unknown"
    elif values[2] == 0:
        verdict = "pipeline OK, hosting blocked"
    else:
        verdict = "pipeline + hosting OK"
    return ["?" if v is None else f"{v:g}" for v in values], verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", nargs="*", help="default: all enabled commercial AWS regions")
    parser.add_argument("--alternatives", action="store_true", help="also show positive instance quotas")
    args = parser.parse_args()
    session = boto3.Session()
    regions = args.regions
    if not regions:
        try:
            enabled = session.client("ec2", region_name="us-east-1").describe_regions()["Regions"]
            regions = sorted(r["RegionName"] for r in enabled)
        except (ClientError, BotoCoreError) as error:
            sys.exit(f"Could not list enabled regions: {error}\n"
                     "Specify regions explicitly, e.g. python -m vehicle_failure.aws.check_quotas us-east-1 us-west-2")
    print("Applied instance limits, before current usage. ? means unavailable.")
    print(f"{'Region':17}", *(f"{v:>14}" for v in STAGES.values()))
    print(f"{'':17}", *(f"{stage:>14}" for stage in STAGES))
    failed = False
    for region in regions:
        try:
            quotas = read_quotas(session.client("service-quotas", region_name=region))
        except (ClientError, BotoCoreError) as error:
            reason = error.response["Error"]["Code"] if isinstance(error, ClientError) else str(error)
            print(f"{region:17} {'?':>14} {'?':>14} {'?':>14}  {reason}", flush=True)
            failed = True
            continue
        values, verdict = summary(quotas)
        print(f"{region:17}", *(f"{n:>14}" for n in values), " " + verdict, flush=True)
        if args.alternatives:
            for stage in STAGES:
                suffix = f" for {stage} usage"
                positive = sorted(f"{name.removesuffix(suffix)}={value:g}"
                                  for name, value in quotas.items()
                                  if name.startswith("ml.") and name.endswith(suffix) and value > 0)
                if positive:
                    print(f"  {stage}: {', '.join(positive)}")
    if failed:
        sys.exit("Some regions could not be read. Check servicequotas:ListServiceQuotas access.")


if __name__ == "__main__":
    main()
