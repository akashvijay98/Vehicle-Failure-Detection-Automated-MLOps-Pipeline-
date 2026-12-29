from unittest.mock import Mock

import pytest

from vehicle_failure.aws import config, manage_endpoint


def test_unapproved():
    aws = Mock()
    aws.describe_model_package.return_value = {"ModelApprovalStatus": "PendingManualApproval"}
    with pytest.raises(ValueError):
        manage_endpoint.deploy(aws, "package", "name", "role")
    aws.create_model.assert_not_called()


def test_endpoint_compute():
    aws = Mock()
    aws.describe_model_package.return_value = {
        "ModelApprovalStatus": "Approved", "ModelPackageStatus": "Completed"}
    manage_endpoint.deploy(aws, "package", "name", "role")
    variant, = aws.create_endpoint_config.call_args.kwargs["ProductionVariants"]
    assert variant["InstanceType"] == config.INFERENCE_INSTANCE
    assert variant["InitialInstanceCount"] == 1
