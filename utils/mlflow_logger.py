import os
import torch
import mlflow

class MLFLow_Logger:
    def __init__(self, config):
        self.mlflow = mlflow
        self.config = config
        os.environ["MLFLOW_TRACKING_URI"] = config.mlflow_uri
        os.environ["DATABRICKS_HOST"] = config.mlflow_uri
        os.environ["MLFLOW_TRACKING_TOKEN"] = config.token
        os.environ["DATABRICKS_TOKEN"] = config.token
        mlflow.set_experiment(f"/Users/{config.mlflow_email}/{config.mlflow_experiment_name}") 
        
    def log_params(self):
        self.mlflow.log_params(self.config.__dict__)
        
    def log_metrics(self, step, **kwargs):
        self.mlflow.log_metrics(kwargs, step=step)
        
    def log_policy_artifacts(self, step, **kwargs):
        if step % self.config.log_artifacts_per_step == 0 and step != 0:
            for keyword, model in kwargs.items():
                if keyword == "policy_network":
                    path = f"/tmp/{self.config.save_load_path_policy}_Step:_{step}.pt"
                    torch.save(model.state_dict(), path)
                    self.mlflow.log_artifact(path)
                elif keyword == "value_network":
                    path = f"/tmp/{self.config.save_load_path_value}_Step:_{step}.pt"
                    torch.save(model.state_dict(), path)
                    self.mlflow.log_artifact(path)
                    
    def log_per_step_accuracy(self, data, step):
        vis_cumulative = 0
        invis_cumulative = 0
        target_cumulative = 0
        for i in range(len(data["vis"])):
            vis_cumulative += data["vis"][i]
            invis_cumulative += data["invis"][i]
            target_cumulative += data["target"][i]
            self.mlflow.log_metric(f"Visible nodes accuracy curve (Step {step})", vis_cumulative, i)
            self.mlflow.log_metric(f"Invisible nodes accuracy curve (Step {step})", invis_cumulative, i)
            self.mlflow.log_metric(f"Target nodes cumulative (Step {step})", target_cumulative, i)