import torch
from utils.SanitationGraphData import SanitationGraphTravelingAgent

class PerStepAccuracy:
    def __init__(self, baseline_model, t0_graph, mlflow_logger, config):
        self.baseline_model = baseline_model
        self.t0_graph = t0_graph
        self.log = {}
        self.mlflow_logger = mlflow_logger
        self.total_operations = config.per_step_accuracy_amount
        self.num_operations = 0
        
    def visibility_masks(self, graph, action):
        if type(graph) == SanitationGraphTravelingAgent:
            node_idx = graph.state["idx"]
        else:
            raise NotImplementedError("Graph type not yet implemented.")
        mask_vis = torch.zeros(graph.num_nodes, dtype=bool)
        mask_invis = mask_vis.clone()
        mask_targets = mask_vis.clone()
        mask_vis[node_idx] = 1
        mask_invis[~node_idx] = 1
        
        target_nodes = []
        category, action = action
        
        if category == 1:
            real_idx = graph.state['edge_idx'][action]
            target_nodes = [real_idx[0], real_idx[1]]
        elif category == 0:
            target_nodes = [action // graph.num_features]
        mask_targets[target_nodes] = 1 
         
        return mask_vis, mask_invis, mask_targets
    
    def step(self, dataset_t, pt_min, pt, step, action):
        if self.num_operations >= self.total_operations: 
            return 
            
        vis, invis, targets = self.visibility_masks(dataset_t, action) 
        
        if step not in self.log.keys():
            self.log[step] = self._gen_empty_ep_log()
        
        reward = (pt - pt_min)
        reward_vis = reward[vis]
        reward_invis = reward[invis]
        reward_target = reward[targets]
        
        self.log[step]["vis"].append(reward_vis.sum())
        self.log[step]["invis"].append(reward_invis.sum())
        self.log[step]["target"].append(reward_target.sum())
        
    def _gen_empty_ep_log(self):
        return {
            "vis": [],
            "invis": [],
            "target": []
        }
        
    def flush(self, step):
        if self.num_operations >= self.total_operations: 
            return 
        
        data = self.log[step]
        self.mlflow_logger.log_per_step_accuracy(data, step)
        self.num_operations += 1