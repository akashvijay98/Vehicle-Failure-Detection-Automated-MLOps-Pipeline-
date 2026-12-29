from unittest.mock import Mock

from vehicle_failure.aws import check_quotas


def test_regional_quotas():
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [
        {"Quotas": [{"QuotaName": "ml.m5.large for processing job usage", "Value": 1}]},
        {"Quotas": [{"QuotaName": "ml.m5.xlarge for training job usage", "Value": 2},
                    {"QuotaName": "ml.m5.xlarge for endpoint usage", "Value": 0}]}]
    data = check_quotas.read_quotas(client)
    assert check_quotas.summary(data) == (["1", "2", "0"], "pipeline OK, hosting blocked")
    data["ml.m5.xlarge for endpoint usage"] = 1
    assert check_quotas.summary(data)[1] == "pipeline + hosting OK"
    data["ml.m5.large for processing job usage"] = 0
    assert check_quotas.summary(data)[1] == "pipeline blocked"
    assert check_quotas.summary({}) == (["?", "?", "?"], "pipeline unknown")
