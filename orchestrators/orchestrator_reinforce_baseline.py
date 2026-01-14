import torch
from tqdm.auto import tqdm
from utils.traintest import eval
import gc
import datetime
import os
import csv

class Orchestrator:
    def __init__(self, data, baseline_model, config, agent, pi, env, mlflow_logger):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = data
        self.baseline_model = baseline_model
        self.baseline_model.eval()
        for param in self.baseline_model.parameters():
            param.requires_grad = False
        self.lr = config.lr
        self.episodes = config.episodes
        self.pi = pi
        self.env = env
        self.config = config
        self.agent = agent
        self.mlflow_logger = mlflow_logger
        self.num_action_categories = {
            0: 0,
            1: 0,
            2: 0
        }
        
    def fit(self, episode=-1, policy_network_state_dict=None, value_state_dict = None, optimizer_state_dict=None, mlflow_run_id=None, checkpoint_reader_writer = None, dbx=None, logging_orchestrator = None):        
        with self.mlflow_logger.mlflow.start_run(run_id=mlflow_run_id) as run:
            if mlflow_run_id == None:
                self.mlflow_logger.log_params() 
            if policy_network_state_dict and optimizer_state_dict and value_state_dict:
                self.agent.load_state_dicts(optimizer_state_dict, policy_network_state_dict, value_state_dict)
            
            print("Learning rate:", self.lr)
            
            bar = tqdm(range(episode + 1, self.episodes + 1), leave=True, position=0, desc="Training Episodes", initial=episode + 1, total = self.episodes) 
            self.data = self.data.to(self.device)
            acc_before_train = eval(self.baseline_model, self.data, self.data.train_mask)
            acc_before_val = eval(self.baseline_model, self.data, self.data.val_mask)
            for episode in bar:
                last_state = self.generate_episode(episode)
                if self.config.algorithm == 'ParallelUniverse':
                    last_state.reset_state(True)
                loss = self.agent.learn()
                reward_sum = sum(self.agent.rewards)
                policy_loss = sum(self.agent.policy_losses) / len(self.agent.policy_losses)
                value_loss = sum(self.agent.value_losses) / len(self.agent.value_losses)
                
                acc = eval(self.baseline_model, last_state, self.data.train_mask)
                val_acc = eval(self.baseline_model, last_state, self.data.val_mask)
                del last_state
                
                kwargs = {
                    'metrics': {
                        'Loss_Mean': loss, 'Acc_Train_Before': acc_before_train,
                        'Acc_Train_After' : acc, 'Acc_Val_Before': acc_before_val,
                        'Acc_Val_After': val_acc, 'Reward_Sum': reward_sum,
                        'Num_MaskNF': self.agent.num_action_categories[0], 'Num_Drop_Edge': self.agent.num_action_categories[1],
                        'Num_Skip': self.agent.num_action_categories[2], "Loss_Policy": policy_loss,
                        "Num_Pick": self.agent.num_action_categories[3], "Num_Revert": self.agent.num_action_categories[4],
                        "Entropy_DropEdge": self.agent.entropies_dropedge.mean().item(),
                        "Loss_Value": value_loss
                        },
                    'checkpoint': {
                        'policy_network': self.agent.policy_network,
                        'value_network': self.agent.value_network,
                        'optimizer': self.agent.optimizer,
                        'score': reward_sum,
                        "logger_orchestrator_metrics_list" : logging_orchestrator.metrics_list
                        },
                    'step': episode 
                }
                
                if logging_orchestrator: 
                    logging_orchestrator.log(**kwargs)
                
                self.agent.reset()
                gc.collect() 
    
    def generate_episode(self, episode):
        t = 0
        ep_length = self.config.total_steps
        if self.config.steps_multiplier and episode % 10 == 0:
            self.config.total_steps = int(self.config.steps_multiplier * self.config.total_steps)
        self.data.reset_state()
        st = self.data.clone() 
        st.reset_state()
        reward = -1
        self.num_action_categories = {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 0
        }
        
        step_bar = tqdm(range(ep_length), desc=f"  Steps", leave=True, position=0) 
        for t in step_bar:
            t += 1
            at = self.agent.select_action(st)
            value = self.agent.estimate_value(st)
            nst, reward, terminated, info = self.env.step(at, st)
            self.agent.rewards.append(reward)
            self.agent.values.append(value)
            st = nst.clone()
            
            category, _ = at
            self.num_action_categories[category.item()] += 1
            
        self.env.reset()
        return st
    
    def evaluate(self, mask, verbose=True):
        def toggle_params(value):
            for network in [self.agent.policy_network, self.agent.value_network]:
                if hasattr(network, "cat_select"):
                    for p in network.cat_select.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No cat select found")

                if hasattr(network, "drop_edge"):
                    for p in network.drop_edge.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No drop edge found")

                if hasattr(network, "mask_nf"):
                    for p in network.mask_nf.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No masknf found")

        toggle_params(False)
        sT = self.generate_episode(1)
        scores_before = eval(self.baseline_model, self.data, mask, True)
        scores_after = eval(self.baseline_model, sT, mask, True)
        print(
            f"--- SCORES BEFORE RL-Sanitize ---\n"
            f"Acc: {scores_before['acc']:.4f} | "
            f"Precision: {scores_before['precision']:.4f} | "
            f"Recall: {scores_before['recall']:.4f} | "
            f"F1: {scores_before['f1']:.4f} | "
            f"AUC: {scores_before['auc']:.4f}"
        )

        print(
            f"--- SCORES AFTER RL-Sanitize ---\n"
            f"Acc: {scores_after['acc']:.4f} | "
            f"Precision: {scores_after['precision']:.4f} | "
            f"Recall: {scores_after['recall']:.4f} | "
            f"F1: {scores_after['f1']:.4f} | "
            f"AUC: {scores_after['auc']:.4f}"
        )

        self.agent.reset()
        toggle_params(True)
        return scores_after
