"""AWS configuration is explicit so imports never provision resources."""
import os

NAME = "ScaniaAPS"
PREFIX = "vehicle-failure"
PROCESSING_INSTANCE = "ml.m5.large"
TRAINING_INSTANCE = "ml.m5.xlarge"
INFERENCE_INSTANCE = "ml.m5.xlarge"


def settings():
    return tuple(os.environ[key] for key in
                 ("AWS_DEFAULT_REGION", "ROLE_ARN", "BUCKET", "IMAGE_URI"))
