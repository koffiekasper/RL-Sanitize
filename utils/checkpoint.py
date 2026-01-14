import os
import re
import torch
import random
import numpy as np

class CheckpointReaderWriter:
    def __init__(self, folder_path, experiment_name, config):
        self.folder_path = folder_path
        self.experiment_name = experiment_name
        self.keep_every = config.checkpoint_keep_every_n
        self.keep_newest = config.checkpoint_keep_newest_n
        self.keep_best_n = config.checkpoint_keep_best_n
        self.best_scores = []
        self.config = config
        
    def write(self, episode, 
              policy_network, optimizer,
              mlflow_run_id, value_network=None, logger_orchestrator_metrics_list = None, score=None):
        file_name = f"checkpoint_episode_{episode}_.pt"
        full_path = f"{self.folder_path}/{self.experiment_name}/{file_name}"
        os.makedirs(os.path.dirname(full_path), exist_ok=True)

        torch.save({
            'episode' : episode,
            'policy_state_dict' : policy_network.state_dict(),
            'value_state_dict' : value_network.state_dict() if value_network else None,
            'optimizer_state_dict' : optimizer.state_dict(),
            "mlflow_run_id" : mlflow_run_id,
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate(),
            'logger_orchestrator_metrics_list' : logger_orchestrator_metrics_list
        }, full_path)
        
        self.clear_old_checkpoints(keep_last_n = self.keep_newest)
        return full_path
        
    def read(self, episode, device="cpu"):
        file_name = f"checkpoint_episode_{episode}_.pt"
        full_path = f"{self.folder_path}/{self.experiment_name}/{file_name}"

        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Checkpoint not found: {full_path}")

        checkpoint = torch.load(full_path, map_location=device, weights_only=False)
       
        cpu_rng_state = checkpoint['rng_state']
        cpu_rng_state = cpu_rng_state.cpu().clone().to(torch.uint8)            
        torch.set_rng_state(cpu_rng_state)
        if checkpoint['cuda_rng_state'] and torch.cuda.is_available():
            cuda_rng_state = checkpoint['cuda_rng_state']
            
            cuda_rng_state_fixed = [
                state.cpu().to(torch.uint8)
                for state in cuda_rng_state
            ]
            
            torch.cuda.set_rng_state_all(cuda_rng_state_fixed)
        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['python_rng_state'])

        policy_state_dict = checkpoint['policy_state_dict']
        optimizer_state_dict = checkpoint['optimizer_state_dict']
        value_state_dict = checkpoint['value_state_dict'] if checkpoint.get('value_state_dict') else None
        mlflow_run_id = checkpoint['mlflow_run_id']
        logger_orchestrator_metrics_list = checkpoint["logger_orchestrator_metrics_list"]
        
        for i in range(len(optimizer_state_dict['param_groups'])):
            if i == 0:
                lr = self.config.lr * self.config.mask_nf_lr_coef
            elif i == 1:
                lr = self.config.lr * self.config.drop_edge_lr_coef
            elif i == 2:
                lr = self.config.lr * self.config.category_lr_coef
            elif i == 3:
                lr = self.config.lr * self.config.value_lr_coef
            else:
                raise KeyError("")
            optimizer_state_dict['param_groups'][i]['lr'] = lr
        return policy_state_dict, value_state_dict if value_state_dict else None, optimizer_state_dict, mlflow_run_id, logger_orchestrator_metrics_list
    
    def get_latest_checkpoint(self):
        folder = os.path.join(self.folder_path, self.experiment_name)
        if not os.path.exists(folder):
            return None, None

        pattern = re.compile(r"checkpoint_episode_(\d+)_\.pt$")
        checkpoints = []
        for fname in os.listdir(folder):
            match = pattern.match(fname)
            if match:
                episode = int(match.group(1))
                checkpoints.append((episode, os.path.join(folder, fname)))

        if not checkpoints:
            return None, None

        latest_episode, latest_path = max(checkpoints, key=lambda x: x[0])
        return latest_path, latest_episode

    def clear_old_checkpoints(self, keep_last_n=5):
        folder = os.path.join(self.folder_path, self.experiment_name)
        if not os.path.exists(folder):
            print(f"No checkpoint folder found at {folder}")
            return
        
        pattern = re.compile(r"checkpoint_episode_(\d+)_\.pt$")
        checkpoints = []
        for fname in os.listdir(folder):
            match = pattern.match(fname)
            if match:
                episode = int(match.group(1))
                checkpoints.append((episode, os.path.join(folder, fname)))

        if not checkpoints:
            print(f"No checkpoints found in {folder}")
            return

        checkpoints.sort(key=lambda x: x[0])
        episodes = [ep for ep, _ in checkpoints]

        keep_episodes = set(episodes[-keep_last_n:])
        if hasattr(self, "keep_every") and self.keep_every > 0:
            keep_episodes |= {ep for ep in episodes if ep % self.keep_every == 0}

        deleted = []
        for ep, path in checkpoints:
            if ep not in keep_episodes:
                try:
                    os.remove(path)
                    deleted.append(ep)
                except Exception as e:
                    print(f"Failed to remove {path}: {e}")


    def write_if_best(self, episode, score,
                      policy_network, optimizer,
                      mlflow_run_id, value_network=None, logger_orchestrator_metrics_list = None):
        folder = os.path.join(self.folder_path, self.experiment_name)
        os.makedirs(folder, exist_ok=True)

        if len(self.best_scores) < self.keep_best_n or score > min(s for _, s, _ in self.best_scores):
            file_name = f"checkpoint_best_ep{episode}_score{score:.4f}.pt"
            full_path = os.path.join(folder, file_name)

            torch.save({
                'episode' : episode,
                'score' : score,
                'policy_state_dict' : policy_network.state_dict(),
                'value_state_dict' : value_network.state_dict() if value_network else None,
                'optimizer_state_dict' : optimizer.state_dict(),
                'mlflow_run_id' : mlflow_run_id,
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'numpy_rng_state': np.random.get_state(),
                'python_rng_state': random.getstate(),
                "logger_orchestrator_metrics_list": logger_orchestrator_metrics_list
            }, full_path)

            self.best_scores.append((episode, score, full_path))
            self.best_scores.sort(key=lambda x: x[1], reverse=True)

            if len(self.best_scores) > self.keep_best_n:
                to_delete = self.best_scores[self.keep_best_n:]
                self.best_scores = self.best_scores[:self.keep_best_n]
                for ep, sc, path in to_delete:
                    try:
                        if os.path.exists(path):
                            os.remove(path)
                            print(f"Deleted checkpoint outside top-{self.keep_best_n}: ep={ep}, score={sc:.4f}")
                    except Exception as e:
                        print(f"Failed to delete {path}: {e}")

            print(f"[Best checkpoint saved] Episode {episode} (score={score:.4f})")
            return full_path

        else:
            print(f"[Skipped] Episode {episode} (score={score:.4f}) not in top-{self.keep_best_n}")
            return None

    def read_file(self, path, device="cpu"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=device, weights_only=False)

        cpu_rng_state = checkpoint['rng_state']
        cpu_rng_state = cpu_rng_state.cpu().clone().to(torch.uint8)
        torch.set_rng_state(cpu_rng_state)

        if checkpoint['cuda_rng_state'] and torch.cuda.is_available():
            cuda_rng_state_fixed = [
                state.cpu().to(torch.uint8)
                for state in checkpoint['cuda_rng_state']
            ]
            torch.cuda.set_rng_state_all(cuda_rng_state_fixed)

        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['python_rng_state'])

        policy_state_dict = checkpoint['policy_state_dict']
        optimizer_state_dict = checkpoint['optimizer_state_dict']
        value_state_dict = checkpoint.get('value_state_dict')
        mlflow_run_id = checkpoint['mlflow_run_id']
        logger_orchestrator_metrics_list = checkpoint["logger_orchestrator_metrics_list"]

        return (
            policy_state_dict,
            value_state_dict if value_state_dict else None,
            optimizer_state_dict,
            mlflow_run_id,
            logger_orchestrator_metrics_list
        )
