import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.action_dist import ActionDistTravelingNoMask as ActionDist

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
        
        self.reset_hidden_state()
        
    def forward(self, state):
        if self.mode == "actor":
            probs_c = self.select_category(state)
            logits_d = self.select_drop_edge(state)
            return ActionDist(probs_c, None, logits_d, self.config)

        elif self.mode == "critic":
            value = self.val_drop_edge(state).mean()
            return value
        
    def select_category(self, state):
        z_state = state.state["z"].flatten()
        cp = self.cat_select(z_state)
        return cp

    def select_drop_edge(self, state):
        z_edges = state.state["z_edges"].to(device)

        edges_status = state.state["edges_status"].to(device)

        x = torch.cat((z_edges, edges_status.unsqueeze(1)), dim=1)

        logits = self.drop_edge(x)
        return logits

    def val_drop_edge(self, state):
        z_edges = state.state["z_edges"].to(device)
        edges_status = state.state["edges_status"].to(device)
        x = torch.cat([z_edges, edges_status.unsqueeze(1)], dim=1)
        return self.drop_edge(x)

    def reset_hidden_state(self):
        self.hT = torch.zeros(2, 1, self.hidden_state_size, device=device)
    
    def parameters(self):
        return list(self.drop_edge.parameters()) + list(self.cat_select.parameters())


class DropEdgeModel(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        self.mode = mode
        self.query = nn.Parameter(torch.randn(config.context_dim))  

        z_dim = config.z_dim
        context_dim = config.context_dim
        neurons = config.neurons_dropedge
        layers = config.layers_drop_edge

        self.context_encoder = nn.Sequential(
            nn.Linear(z_dim * 2, context_dim),
            nn.LayerNorm(context_dim),
            nn.ReLU()
        )
        
        self.config = config

        input_dim = 2 * context_dim + 1

        fc_layers = []
        fc_layers.append(nn.Linear(input_dim, neurons))
        for _ in range(layers):
            fc_layers += [nn.ReLU(), nn.Linear(neurons, neurons)]
        self.mlp = nn.Sequential(*fc_layers).to(device)

        self.output = nn.Linear(neurons, 1).to(device)

    def forward(self, x):
        x = x.to(device)
        edge_feats, edge_status = x[:, :-1], x[:, -1].unsqueeze(1)

        ctx = self.context_encoder(edge_feats)
        
        attn = torch.softmax(ctx @ self.query / (self.config.context_dim ** 0.5), dim=0)
        pooled = (attn.unsqueeze(-1) * ctx).sum(dim=0)
        edge_repr = torch.cat([ctx, pooled.expand_as(ctx)], dim=1)

        h = torch.cat([edge_repr, edge_status], dim=1)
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
        self.output = nn.Linear(neurons, 2).to(device)

    def forward(self, x):
        x = F.relu(self.input(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        return F.softmax(self.output(x), dim=-1)
