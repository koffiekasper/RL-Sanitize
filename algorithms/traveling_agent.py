import torch.nn as nn
import torch.nn.functional as F
from utils.action_dist import ActionDist
from torch.distributions import Categorical
import torch

global device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PolicyNetwork(nn.Module):
    def __init__(self, config, n_dim, num_y, baseline_model, mode):
        super().__init__()
        self.config = config
        self.z_dim = self.config.z_dim
        self.hidden_state_size = self.config.neurons_category
        self.n_dim = n_dim 
        self.num_y = num_y
        self.baseline_model = baseline_model.to(device)
        self.batch_size = config.batch_size
        
        self.mode = mode
        
        self.cat_select = CategorySelectionModel(self.config).to(device)
        self.mask_nf = MaskNFModel(self.config, self.n_dim, mode=self.mode).to(device) 
        self.drop_edge = DropEdgeModel(self.config, mode=self.mode).to(device) 
        
        self.reset_hidden_state()
        
    def forward(self, state):
        if self.mode == "actor":
            probs_c = self.select_category(state)
            probs_d = self.select_drop_edge(state)
            probs_m = self.select_mask_nf(state)
            return ActionDist(probs_c, probs_m, probs_d, self.config)

        elif self.mode == "critic":
            drop_out = self.val_drop_edge(state)
            drop_val = drop_out.mean()
            
            mask_out = self.val_mask_nf(state)
            mask_val = mask_out.mean()
            
            value = (mask_val + drop_val) / 2.0
            return value
        
    def select_category(self, state):
        z_state = state.state["z"].flatten()
        cp = self.cat_select(z_state)
        return cp
    
    def val_mask_nf(self, state):
        z = state.state["z"].to(device).reshape(-1, self.z_dim)
        return self.mask_nf(z)

    def select_mask_nf(self, state):
        z = state.state["z"].to(device).reshape(-1, self.z_dim)
        probs_cpu = []
        for i in range(0, z.size(0), self.batch_size):
            z_batch = z[i:i + self.batch_size]
            probs_batch = self.mask_nf(z_batch)
            probs_cpu.append(probs_batch.cpu())
            del probs_batch
            torch.cuda.empty_cache()
        probs = torch.cat(probs_cpu, dim=0)
        return probs.to(device)

    def select_drop_edge(self, state):
        z = state.state["z_edges"].to(device)
        edges = state.state["edges_status"].to(device)
        probs_cpu = []
        for i in range(0, z.size(0), self.batch_size):
            z_batch = z[i:i+self.batch_size]
            edges_batch = edges[i:i+self.batch_size]
            x = torch.cat((z_batch, edges_batch.unsqueeze(1)), dim=1)
            probs_batch = self.drop_edge(x)
            probs_cpu.append(probs_batch.cpu())
            del probs_batch
            torch.cuda.empty_cache()
        probs = torch.cat(probs_cpu, dim=0)
        return probs.to(device)
    
    def val_drop_edge(self, state):
        z = state.state["z_edges"].to(device)
        edges = state.state["edges_status"].to(device)
        x = torch.cat([z, edges.unsqueeze(1)], dim=1)
        return self.drop_edge(x)


    def reset_hidden_state(self):
        self.hT = torch.zeros(2, 1, self.hidden_state_size, device=device)
    
    def parameters(self):
        return list(self.mask_nf.parameters())  + list(self.drop_edge.parameters()) + list(self.cat_select.parameters())
 

class MaskNFModel(nn.Module):
    def __init__(self, config, n_dim, mode):
        super().__init__()
        neurons = config.neurons_masknf
        neurons_out = n_dim if mode == 'actor' else 1
        self.mode = mode
        
        self.dropout_prob = config.dropout_prob
        self.input = nn.Linear(config.z_dim, neurons).to(device) 
        self.fc_layers = nn.ModuleList([
            nn.Linear(neurons, neurons).to(device)
            for _ in range(config.layers_mask_nf)
        ])
        self.output = nn.Linear(neurons, neurons_out).to(device)
    
    def forward(self, x):
        x = x.to(device)
        x = self.input(x)
        for fc in self.fc_layers:
            x = F.relu(fc(x))
            x = F.dropout(x, p=self.dropout_prob, training=self.training)
        if self.mode == 'actor':
            return torch.sigmoid(self.output(x))
        elif self.mode == 'critic':
            aggregated_x = torch.mean(x, dim=0)
            return self.output(aggregated_x)
    

class DropEdgeModel(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        self.mode = mode
        input_dimensionality = config.z_dim * 2 + 1
        neurons = config.neurons_dropedge
        self.input = nn.Linear(input_dimensionality, neurons).to(device)
        self.fc_layers = nn.ModuleList([
            nn.Linear(neurons, neurons).to(device) 
            for _ in range(config.layers_drop_edge)
        ])
        self.output = nn.Linear(neurons, 1).to(device) 

    def forward(self, x):
        x = x.to(device) 
        x = self.input(x)
        for fc in self.fc_layers:
            x = F.relu(fc(x))
            x = F.dropout(x, p=self.dropout_prob, training=self.training)
        if self.mode == 'actor':
            return torch.sigmoid(self.output(x))
        elif self.mode == 'critic':
            aggregated_x = torch.mean(x, dim=0)
            return self.output(aggregated_x)
    

class CategorySelectionModel(nn.Module):
    def __init__(self, config):
        super(CategorySelectionModel, self).__init__()
        self.dropout_prob = config.dropout_prob
        neurons = config.neurons_category
        self.input_dim = config.traveling_n_state * config.z_dim
        self.input = nn.Linear(self.input_dim, neurons).to(device)
        self.fc1 = nn.Linear(neurons, neurons).to(device)
        self.fc2 = nn.Linear(neurons, neurons).to(device)
        self.output = nn.Linear(neurons, 3).to(device)

    def forward(self, x):
        x = F.relu(self.input(x))
        x = F.dropout(x, p = self.dropout_prob, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = self.output(x)
        return F.softmax(x, dim=-1)
