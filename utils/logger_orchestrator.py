import tqdm
import os
import csv

class LoggerOrchestrator:
    def __init__(self, mlflow_logger, config, checkpoint_reader_writer, write_folder):
        self.checkpoint_reader_writer = checkpoint_reader_writer
        self.mlflow_logger = mlflow_logger
        self.mlflow_enabled = config.logger_mlflow_enabled
        self.csv_logging_enabled = config.logger_csv_logging_enabled
        self.csv_logging_frequency = config.logger_csv_logging_frequency
        self.write_folder = write_folder
        self.metrics_list = []
        
    def load_metrics(self, metrics_list):
        self.metrics_list = metrics_list
        
    def log(self, **kwargs):
        step = kwargs.pop('step')
        run_id = self.mlflow_logger.mlflow.active_run().info.run_id
        self.mlflow_logger.log_metrics(step, **kwargs['metrics'])
        self.metrics_list.append(kwargs['metrics'])
        
        if self.checkpoint_reader_writer != None:
            self.checkpoint_reader_writer.write_if_best(step, mlflow_run_id = run_id, **kwargs['checkpoint'])
            self.checkpoint_reader_writer.write(mlflow_run_id = run_id, episode = step, **kwargs['checkpoint'])
            if step % self.csv_logging_frequency == 0:
                self.dump_csv(run_id)
    
    def dump_csv(self, run_id):
        path = os.path.join(self.write_folder, f"{run_id}.csv")
        os.makedirs(self.write_folder, exist_ok=True)

        if not self.metrics_list:
            return

        header = list(self.metrics_list[0].keys())
        file_exists = os.path.isfile(path)

        with open(path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow(header)

            for metrics in self.metrics_list:
                writer.writerow([metrics[k] for k in header])

        self.metrics_list.clear()
