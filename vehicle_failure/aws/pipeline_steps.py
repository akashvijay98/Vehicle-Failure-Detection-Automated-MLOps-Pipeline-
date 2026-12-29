"""SageMaker steps for the vehicle failure pipeline."""

from vehicle_failure.aws.config import INFERENCE_INSTANCE, NAME, TRAINING_INSTANCE

PROCESSING_DIR = "/opt/ml/processing"


def processing_output(root, name):
    """Store outputs separately for each pipeline execution."""
    from sagemaker.processing import ProcessingOutput
    from sagemaker.workflow.execution_variables import ExecutionVariables
    from sagemaker.workflow.functions import Join

    destination = Join(on="/", values=[root, ExecutionVariables.PIPELINE_EXECUTION_ID, name])
    return ProcessingOutput(
        output_name=name,
        source=f"{PROCESSING_DIR}/{name}",
        destination=destination,
    )


def processing_job_config(common, instance_type):
    """Configure the container shared by preprocessing and evaluation."""
    from sagemaker.processing import Processor

    return Processor(
        **common,
        instance_count=1,
        instance_type=instance_type,
        entrypoint=["python", "/app/ml.py"],
        max_runtime_in_seconds=1800,
    )


def preprocessing_step(processor, root):
    """Split the raw archive into training, validation and test data."""
    from sagemaker.processing import ProcessingInput
    from sagemaker.workflow.steps import ProcessingStep

    raw_data = ProcessingInput(
        source=f"{root}/raw/aps.zip",
        destination=f"{PROCESSING_DIR}/raw",
    )
    job = processor.run(
        arguments=["preprocess"],
        inputs=[raw_data],
        outputs=[
            processing_output(root, "train"),
            processing_output(root, "validation"),
            processing_output(root, "test"),
        ],
    )
    return ProcessingStep(name="Preprocess", step_args=job)


def training_step(common, root, train_data_uri, validation_data_uri):
    """Use a SageMaker Training job, which packages the model automatically."""
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput
    from sagemaker.workflow.steps import TrainingStep

    trainer = Estimator(
        **common,
        instance_count=1,
        instance_type=TRAINING_INSTANCE,
        output_path=f"{root}/models",
        max_run=3600,
        disable_profiler=True,
        debugger_hook_config=False,
    )
    inputs = {
        "train": TrainingInput(s3_data=train_data_uri),
        "validation": TrainingInput(s3_data=validation_data_uri),
    }
    step = TrainingStep(name="TuneAndTrain", step_args=trainer.fit(inputs=inputs))
    return step, step.properties.ModelArtifacts.S3ModelArtifacts


def processing_training_step(common, root, train_data_uri, validation_data_uri, instance_type):
    """Run training on a Processing instance using the published image."""
    from sagemaker.processing import Processor, ProcessingInput
    from sagemaker.workflow.functions import Join
    from sagemaker.workflow.steps import ProcessingStep

    # Processing jobs must package the model themselves for registration.
    command = (
        "import shutil; from ml import PROC, train; "
        "train(PROC, PROC/'model'); "
        "shutil.make_archive(str(PROC/'artifact/model'), 'gztar', PROC/'model')"
    )
    trainer = Processor(
        **common,
        instance_count=1,
        instance_type=instance_type,
        entrypoint=["python", "-c", command],
        max_runtime_in_seconds=3600,
    )
    job = trainer.run(
        inputs=[
            ProcessingInput(source=train_data_uri, destination=f"{PROCESSING_DIR}/train"),
            ProcessingInput(source=validation_data_uri, destination=f"{PROCESSING_DIR}/validation"),
        ],
        outputs=[processing_output(root, "artifact")],
    )
    step = ProcessingStep(name="TuneAndTrain", step_args=job)
    outputs = step.properties.ProcessingOutputConfig.Outputs
    model_uri = Join(on="/", values=[outputs["artifact"].S3Output.S3Uri, "model.tar.gz"])
    return step, model_uri


def evaluation_step(processor, root, model_uri, test_data_uri):
    """Evaluate the trained model on the held-out test data."""
    from sagemaker.processing import ProcessingInput
    from sagemaker.workflow.steps import ProcessingStep

    job = processor.run(
        arguments=["evaluate"],
        inputs=[
            ProcessingInput(source=model_uri, destination=f"{PROCESSING_DIR}/artifact"),
            ProcessingInput(source=test_data_uri, destination=f"{PROCESSING_DIR}/test"),
        ],
        outputs=[processing_output(root, "report")],
    )
    step = ProcessingStep(name="Evaluate", step_args=job)
    outputs = step.properties.ProcessingOutputConfig.Outputs
    return step, outputs["report"].S3Output.S3Uri


def registration(common, model_uri, report_uri):
    """Register the model and its evaluation metrics for manual approval."""
    from sagemaker.model import Model
    from sagemaker.model_metrics import MetricsSource, ModelMetrics
    from sagemaker.workflow.functions import Join
    from sagemaker.workflow.model_step import ModelStep

    evaluation_uri = Join(on="/", values=[report_uri, "evaluation.json"])
    statistics = MetricsSource(s3_uri=evaluation_uri, content_type="application/json")
    model = Model(**common, model_data=model_uri)
    request = model.register(
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=[INFERENCE_INSTANCE],
        transform_instances=[INFERENCE_INSTANCE],
        model_package_group_name=NAME,
        approval_status="PendingManualApproval",
        model_metrics=ModelMetrics(model_statistics=statistics),
    )
    return ModelStep(name="Register", step_args=request)
