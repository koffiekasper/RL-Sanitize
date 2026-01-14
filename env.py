from collections.abc import Callable
import torch
from gymnasium.spaces import Graph, Box,OneOf, Dict, Discrete
import gymnasium as gym
from utils.traintest import eval_softmax, eval
from utils.SanitationGraphData import SanitationGraphParallelUniverse

class RLSanitizeEnv(gym.Env):
    def __init__(self, baseline_model, dataset, config, action_generator, mlflow_logger=None, **kwargs):
        """
        Shared between agents. 
        """
        self.steps_done = 0
        self.curr_ep = 0
        self.total_steps = config.total_steps
        self.baseline_model = baseline_model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset_t0 = dataset
        self.reward_func = config.reward_func
        self.reward_every_step = config.reward_every_step
        self.action_generator = action_generator
        self.reward_scale = config.reward_scale
        self.mlflow_logger = mlflow_logger
       
        self.observation_space = Dict({
            "edge_index" : Discrete(self.dataset_t0.num_edges),
            "x" : Discrete(torch.tensor(self.dataset_t0.x.shape).prod().item())
        })  
        
        self.action_space = Dict({
            "category": Discrete(2),
            "action": Discrete(self.dataset_t0.num_nodes * self.dataset_t0.num_nodes + self.dataset_t0.num_nodes * self.dataset_t0.num_node_features)
        })
        
        self.per_step_accuracy = None 
        if "per_step_accuracy" in kwargs.keys():
            self.per_step_accuracy = kwargs["per_step_accuracy"]
            
        if not self.reward_every_step:
            self.pt_zero = eval_softmax(self.baseline_model, self.dataset_t0) 
    
    def reset(self):
        self.steps_done = 0
        return
    
    def step(self, a, dataset_t):
        act = self.action_generator.generate_action(a)
        if self.reward_every_step:
            pt_min = eval_softmax(self.baseline_model, dataset_t)
        dataset_tplus = act(dataset_t)
        self.steps_done += 1

        finished = self.steps_done == self.total_steps
        if finished:
            self.curr_ep += 1
        
        if self.reward_every_step: 
            if self.reward_func == 'softmax':
                eval_dataset = dataset_tplus
                pt = eval_softmax(self.baseline_model, eval_dataset)
                if type(dataset_tplus) == SanitationGraphParallelUniverse:
                    reward = (pt - pt_min)[dataset_t._target_idx].sum().item()
                else: 
                    reward = (pt - pt_min)[dataset_t.train_mask].sum().item()
                
                if self.per_step_accuracy != None:
                    self.per_step_accuracy.step(dataset_t, pt_min, pt, self.curr_ep, a) 
                    if finished:
                        self.per_step_accuracy.flush(self.curr_ep - 1)
        elif self.reward_every_step == False:
            if self.per_step_accuracy != None:
                self.per_step_accuracy.step(dataset_t, pt_min, pt, self.curr_ep, a) 
                if finished:
                    self.per_step_accuracy.flush(self.curr_ep - 1)
            if finished: 
                if self.reward_func == 'softmax':
                    if type(dataset_tplus) == SanitationGraphParallelUniverse:
                        dataset_tplus.revert_adjustments()
                    pt_min = self.pt_zero
                    pt = eval_softmax(self.baseline_model, dataset_tplus)
                    reward = (pt - pt_min)[dataset_t.train_mask].sum().item()
            else:
                reward = 0 
        
        if type(dataset_tplus)  == SanitationGraphParallelUniverse and a[0].item() not in [2,3]:
            dataset_tplus.parallel_tick()
        
        if reward > 0: 
            reward *= self.reward_scale
         
        return dataset_tplus, reward, finished, None
        
    def render(self):
        raise NotImplementedError
    
    def close(self):
        raise NotImplementedError