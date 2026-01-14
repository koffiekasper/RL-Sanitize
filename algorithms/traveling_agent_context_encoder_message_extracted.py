import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.action_dist import ActionDist as ActionDist

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyNetwork(nn.Module):
    def __init__(self, config, n_dim, num_y, baseline_model, mode):
        super().__init__()
        self.config = config
        self.z_dim = config.z_dim
        self.hidden_state_size = config.neurons_category
        self.n_dim = n_dim 
        self.num_y = num_y
        self.baseline_model = baseline_model.to(device)
        self.batch_size = config.batch_size
        self.mode = mode
        
        self.cat_select = CategorySelectionModel(config).to(device)
        self.drop_edge = DropEdgeModel(config, mode=self.mode).to(device)
        self.mask_nf = MaskNFModel(config, self.n_dim, mode).to(device)
        
        self.reset_hidden_state()
        
    def forward(self, state):
        if self.mode == "actor":
            logits_c = self.select_category(state)
            logits_d = self.select_drop_edge(state)
            logits_m = self.select_mask_nf(state)
            return ActionDist(logits_c, logits_m, logits_d, self.config)

        elif self.mode == "critic":
            value_de = self.val_drop_edge(state)
            value_nf = self.val_mask_nf(state)
            return (value_de + value_nf).mean()
        
    def select_category(self, state):
        z_state = state.state["z"].flatten().to(device)
        cp = self.cat_select(z_state)
        return cp

    def select_drop_edge(self, state):
        z_edges = state.state["z_edges"].to(device)

        edges_status = state.state["edges_status"].to(device)
        
        edges_messages = state.state["edges_messages"].to(device)

        x = torch.cat((z_edges, edges_messages, edges_status.unsqueeze(1)), dim=1)

        logits = self.drop_edge(x)
        return logits

    def val_drop_edge(self, state):
        z_edges = state.state["z_edges"].to(device)
        edges_status = state.state["edges_status"].to(device)
        edges_messages = state.state["edges_messages"].to(device)
        x = torch.cat([z_edges, edges_status.unsqueeze(1), edges_messages], dim=1)
        return torch.mean(self.drop_edge(x))
    
    def select_mask_nf(self, state):
        z = state.state["z"].to(device).reshape(-1, self.z_dim)
        logits = self.mask_nf(z)
        return logits

    def val_mask_nf(self, state):
        z = state.state["z"].to(device).reshape(-1, self.z_dim)
        return torch.mean(self.mask_nf(z))

    def reset_hidden_state(self):
        self.hT = torch.zeros(2, 1, self.hidden_state_size, device=device)
    
    def parameters(self):
        return list(self.drop_edge.parameters()) + list(self.mask_nf.parameters()) + list(self.cat_select.parameters())

class MaskNFModel(nn.Module):
    def __init__(self, config, n_dim, mode):
        super().__init__()
        neurons = config.neurons_masknf
        neurons_out = n_dim if mode == 'actor' else 1
        self.mode = mode
        
        self.dropout_prob = config.dropout_prob
        self.context_encoder = nn.Sequential(
            nn.Linear(config.z_dim, config.context_dim),
            nn.LayerNorm(config.context_dim),
            nn.ReLU()
        ).to(device)
        fc_layers = []
        fc_layers.append(nn.Linear(config.context_dim, neurons))
        for _ in range(config.layers_mask_nf - 1):
            fc_layers += [nn.ReLU(), nn.Linear(neurons, neurons)]
        self.mlp = nn.Sequential(*fc_layers).to(device)
        self.output = nn.Linear(neurons, neurons_out).to(device)
    
    def forward(self, x):
        x = x.to(device)
        x = self.context_encoder(x)
        x = self.mlp(x)
        
        logits = self.output(x)
        return logits

class DropEdgeModel(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        self.mode = mode
        self.message_array_length = config.message_array_length

        z_dim = config.z_dim
        context_dim = config.context_dim
        neurons = config.neurons_dropedge
        layers = config.layers_drop_edge

        self.context_encoder = nn.Sequential(
            nn.Linear(z_dim * 2 + self.message_array_length, context_dim),
            nn.LayerNorm(context_dim),
            nn.ReLU()
        ).to(device)

        input_dim = context_dim + 1 + self.message_array_length
        input_dim_mlp = context_dim + 1

        fc_layers = []
        fc_layers.append(nn.Linear(input_dim_mlp , neurons))
        for _ in range(layers - 1):
            fc_layers += [nn.ReLU(), nn.Linear(neurons, neurons)]
        self.mlp = nn.Sequential(*fc_layers).to(device)

        self.output = nn.Linear(neurons, 1).to(device)

    def forward(self, x):
        x = x.to(device)
        edge_feats, edge_status = x[:, :-1], x[:, -1].unsqueeze(1)


        ctx = self.context_encoder(edge_feats)

        h = torch.cat([ctx, edge_status], dim=1)
        h = self.mlp(h)
        logits = self.output(h).squeeze(-1)
        return logits


class CategorySelectionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        neurons = config.neurons_category
        self.input_dim = config.traveling_n_state * config.z_dim
        self.input = nn.Linear(self.input_dim, neurons).to(device)
        self.fc1 = nn.Linear(neurons, neurons).to(device)
        self.fc2 = nn.Linear(neurons, neurons).to(device)
        self.output = nn.Linear(neurons, 3).to(device)

    def forward(self, x):
        x = F.relu(self.input(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        return self.output(x)
