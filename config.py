import boto3
import sagemaker

session = sagemaker.Session()
role = sagemaker.get_execution_role()

region = session.boto_region_name
bucket = session.default_bucket()
prefix = "vehicle-failure"

print("Region:", region)
print("Bucket:", bucket)
print("Execution role:", role)
