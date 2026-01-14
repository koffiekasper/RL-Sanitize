import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.action_dist import ActionDistParallel as ActionDist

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
        
        self._curr_logits_d_std = None

        self.cat_select = CategorySelectionModel(config).to(device)
        self.drop_edge = DropEdgeModel(config, mode=self.mode).to(device)
        self.mask_nf = MaskNFModel(config, self.n_dim, mode).to(device)
        self.pick = PickEdgeEmbeddingAndEnd(config).to(device)
        self.edge_encoder = EdgeEncoder(config).to(device)

        self.reset_hidden_state()

    def forward(self, state):
        if self.mode == "actor":
            logits_d = self.select_drop_edge(state)
            logits_m = self.select_mask_nf(state)
            input_p = state.state["target_parallel_timeline"].clone()
            logits_p = self.pick(input_p)

            logits_d_clone = logits_d.clone().detach().flatten()
            logits_m_clone = logits_m.clone().detach().flatten()

            d_max = logits_d_clone.max()
            m_max = logits_m_clone.max()
            d_min = logits_d_clone.min()
            m_min = logits_m_clone.min()
            d_mean = logits_d_clone.mean()
            m_mean = logits_m_clone.mean()
            d_std = logits_d_clone.std()
            m_std = logits_m_clone.std()
            d_var = logits_d_clone.var()
            m_var = logits_m_clone.var()
            
            self._curr_logits_d_std = d_std.item()

            input_c = torch.stack(
                [d_max, m_max, d_min, m_min, d_mean, m_mean, d_std, m_std, d_var, m_var]
            )
            input_c = torch.cat([input_c, state.state["target_parallel_timeline"].flatten()])
            logits_c = self.select_category(input_c)
            return ActionDist(logits_c, logits_m, logits_d, logits_p, self.config)

        elif self.mode == "critic":
            value_de = self.val_drop_edge(state)
            value_nf = self.val_mask_nf(state)
            return (value_de + value_nf).mean()

    def select_category(self, x):
        cp = self.cat_select(x)
        return cp

    def select_drop_edge(self, state):
        st = state.state

        z_edges = st["z_edges"].to(device)
        edge_weights = st["edge_weights"].to(device)
        degree_src = st["degree_src"].to(device)
        degree_dst = st["degree_dst"].to(device)
        h_edges = self.edge_encoder(z_edges, degree_src, degree_dst)

        edge_weights = edge_weights.unsqueeze(1).float()
        x = torch.cat([h_edges, edge_weights], dim=1)

        logits = self.drop_edge(x)
        return logits

    def val_drop_edge(self, state):
        logits = self.select_drop_edge(state)
        return logits.mean()

    def select_mask_nf(self, state):
        z = state.state["z_edges"].to(device).reshape(-1, self.z_dim)
        logits = self.mask_nf(z)
        return logits

    def val_mask_nf(self, state):
        z = state.state["z_edges"].to(device).reshape(-1, self.z_dim)
        return torch.mean(self.mask_nf(z))

    def reset_hidden_state(self):
        self.hT = torch.zeros(2, 1, self.hidden_state_size, device=device)

    def parameters(self):
        return (
            list(self.drop_edge.parameters())
            + list(self.mask_nf.parameters())
            + list(self.cat_select.parameters())
        )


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

        fc_layers = [nn.Linear(config.context_dim, neurons)]
        for _ in range(config.layers_mask_nf - 2):
            fc_layers += [nn.ReLU(), nn.Linear(neurons, neurons)]
        self.mlp = nn.Sequential(*fc_layers).to(device)

        self.skip_layer = nn.Linear(neurons + config.context_dim, neurons).to(device)
        self.skip_layer_norm = nn.LayerNorm(neurons).to(device)
        self.output = nn.Linear(neurons, neurons_out).to(device)

    def forward(self, x):
        x = x.to(device)
        ctx = self.context_encoder(x)
        x = self.mlp(ctx)
        x = self.skip_layer_norm(
            F.relu(
                self.skip_layer(
                    torch.cat([x, ctx], dim=1)
                )
            )
        )
        logits = self.output(x)
        return logits


class EdgeEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.z_dim = config.z_dim
        self.context_dim = config.context_dim
        msg_dim = config.message_array_length

        self.node_pair_encoder = nn.Sequential(
            nn.Linear((1 + self.z_dim )* 2, self.context_dim),
            nn.LayerNorm(self.context_dim),
            nn.ReLU(),
        ).to(device)

        self.global_proj = nn.Sequential(
            nn.Linear(self.z_dim * 2, self.context_dim),
            nn.LayerNorm(self.context_dim),
            nn.ReLU(),
        ).to(device)

        self.combine = nn.Sequential(
            nn.Linear(self.context_dim * 2, self.context_dim),
            nn.LayerNorm(self.context_dim),
            nn.ReLU(),
        ).to(device)

    def forward(self, z_edges, degree_src, degree_dst):
        z_edges = z_edges.to(device)
        degree_src = 1 / degree_src.unsqueeze(1).to(device)
        degree_dst = 1 / degree_dst.unsqueeze(1).to(device)

        input_local_ctx = torch.cat([z_edges, degree_src, degree_dst], dim=1)
        local_ctx = self.node_pair_encoder(input_local_ctx)

        global_raw = z_edges.mean(dim=0, keepdim=True)
        global_ctx = self.global_proj(global_raw)
        global_ctx = global_ctx.expand(z_edges.size(0), -1)

        h_edges = self.combine(torch.cat([local_ctx, global_ctx], dim=1))
        return h_edges


class DropEdgeModel(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        self.mode = mode
        self.config = config

        context_dim = config.context_dim
        neurons = config.neurons_dropedge
        layers = config.layers_drop_edge

        input_dim = context_dim + 1

        fc_layers = [nn.Linear(input_dim, neurons), nn.ReLU()]
        for _ in range(layers - 2):
            fc_layers += [nn.Linear(neurons, neurons), nn.ReLU()]
        self.mlp = nn.Sequential(*fc_layers).to(device)

        self.output = nn.Linear(neurons, 1).to(device)
        self.layer_norm = nn.LayerNorm(neurons).to(device)

    def forward(self, x):
        x = x.to(device)
        h = self.mlp(x)
        h = self.layer_norm(h)
        logits = self.output(h).squeeze(-1)
        return logits


class CategorySelectionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        neurons = config.neurons_category
        n_state = config.parallel_n_state
        self.input_dim = 10 + n_state * config.z_dim

        self.input = nn.Linear(self.input_dim, neurons).to(device)
        self.fc1 = nn.Linear(neurons, neurons).to(device)
        self.fc2 = nn.Linear(neurons, neurons).to(device)
        self.output = nn.Linear(neurons, 4).to(device)

    def forward(self, x):
        x = x.to(device)
        x = F.relu(self.input(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        return self.output(x)

class PickEdgeEmbeddingAndEnd(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout_prob = config.dropout_prob
        neurons = 128 
        self.input_dim = config.z_dim 
        
        self.input = nn.Linear(self.input_dim, neurons).to(device)
        self.fc1 = nn.Linear(neurons, neurons).to(device)
        self.fc2 = nn.Linear(neurons, neurons).to(device)
        self.output = nn.Linear(neurons, 1).to(device)
        self.layer_norm = nn.LayerNorm(neurons).to(device)

    def forward(self, x):
        x = x.to(device)
        x = F.relu(self.input(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = F.relu(self.fc2(x))
        x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = self.layer_norm(x)
        logits = self.output(x)
        return logits