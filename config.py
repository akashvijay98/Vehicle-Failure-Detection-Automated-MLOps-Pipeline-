"""AWS configuration is explicit so imports never provision resources."""
import os

NAME = "ScaniaAPS"
PREFIX = "vehicle-failure"
INSTANCE = "ml.m5.large"


def settings():
    return tuple(os.environ[key] for key in
                 ("AWS_DEFAULT_REGION", "ROLE_ARN", "BUCKET", "IMAGE_URI"))
