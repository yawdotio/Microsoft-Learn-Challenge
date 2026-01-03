"""Submit training job to Azure ML."""

import argparse
import json
from pathlib import Path
from azureml.core import Workspace, Environment, Experiment, ScriptRunConfig
from azureml.core.compute import ComputeTarget, AmlCompute
from azureml.core.compute_target import ComputeTargetException


def get_or_create_compute(workspace: Workspace, config: dict):
    """Get or create compute cluster.
    
    Args:
        workspace: Azure ML workspace
        config: Configuration dictionary
        
    Returns:
        Compute target
    """
    compute_name = config['compute_name']
    
    try:
        compute_target = ComputeTarget(workspace=workspace, name=compute_name)
        print(f"Found existing compute target: {compute_name}")
    except ComputeTargetException:
        print(f"Creating new compute target: {compute_name}")
        compute_config = AmlCompute.provisioning_configuration(
            vm_size=config['vm_size'],
            min_nodes=config['min_nodes'],
            max_nodes=config['max_nodes']
        )
        compute_target = ComputeTarget.create(workspace, compute_name, compute_config)
        compute_target.wait_for_completion(show_output=True)
    
    return compute_target


def create_environment(workspace: Workspace):
    """Create Azure ML environment.
    
    Args:
        workspace: Azure ML workspace
        
    Returns:
        Environment
    """
    env = Environment.from_conda_specification(
        name="pytorch-llm-env",
        file_path="requirements.txt"
    )
    env.docker.enabled = True
    env.docker.base_image = "mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.1-cudnn8-ubuntu20.04"
    
    return env


def submit_training(workspace: Workspace, compute_target, environment, config: dict):
    """Submit training job.
    
    Args:
        workspace: Azure ML workspace
        compute_target: Compute target
        environment: Environment
        config: Configuration dictionary
    """
    # Create experiment
    experiment = Experiment(workspace=workspace, name="llm-training")
    
    # Create script run configuration
    script_config = ScriptRunConfig(
        source_directory=".",
        script="src/training/train.py",
        arguments=["--config", "configs/train_config.yaml"],
        compute_target=compute_target,
        environment=environment
    )
    
    # Submit run
    run = experiment.submit(script_config)
    print(f"Submitted run: {run.id}")
    print(f"Run URL: {run.get_portal_url()}")
    
    # Wait for completion (optional)
    # run.wait_for_completion(show_output=True)


def main():
    parser = argparse.ArgumentParser(description="Submit training to Azure ML")
    parser.add_argument("--config", type=str, default="azure/config.json", 
                       help="Path to Azure config file")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Connect to workspace
    workspace = Workspace(
        subscription_id=config['subscription_id'],
        resource_group=config['resource_group'],
        workspace_name=config['workspace_name']
    )
    print(f"Connected to workspace: {workspace.name}")
    
    # Get or create compute
    compute_target = get_or_create_compute(workspace, config)
    
    # Create environment
    environment = create_environment(workspace)
    
    # Submit training
    submit_training(workspace, compute_target, environment, config)


if __name__ == "__main__":
    main()
