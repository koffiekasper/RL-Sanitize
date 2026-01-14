import torch

class ActionGenerator:
    def __init__(self, graph):
        self.num_nodes = graph.num_nodes
        self.num_feats = graph.x.size(1) 
        self.num_edges = graph.edge_index.size(1)
        self.total_actions = self.num_nodes * self.num_feats + self.num_edges

    def generate_action(self, action):
        cat, action = action
        if cat == 1:
            def at(state):
                mask = torch.zeros(state.edge_index.size(1), dtype=torch.bool, device=state.edge_index.device)
                mask[torch.argwhere(action).flatten()] = True
                state._edge_weights[mask] = 0
                return state
            return at
            
        elif cat == 0:
            def at(state):
                mask = torch.zeros_like(state.x, dtype=bool, device=state.x.device)
                mask.flatten()[torch.argwhere(action)] = True
                state.x[mask] = 0 
                return state
            return at
        raise AttributeError("Why are we here")
    
class ActionGeneratorSampled:
    def __init__(self, graph):
        self.num_nodes = graph.num_nodes
        self.num_feats = graph.x.size(1) 
        self.num_edges = graph.edge_index.size(1)
        self.total_actions = self.num_nodes * self.num_feats + self.num_edges
        self.graph = graph
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            # MaskNF
            node, feat = action // self.graph.num_features, action % self.graph.num_features
            def at(state):
                node_indices = state.state["node_indices_as_edges"].flatten()
                real_idx = node_indices[node]
                state.x[real_idx, feat] = 0
                return state
            
        elif category == 1:
            # DropEdge
            def at(state):
                real_idx = state.state['idx'][action]
                mask = torch.zeros(state.edge_index.size(1), dtype=torch.bool, device=state.edge_index.device)
                mask[real_idx] = True
                state._edge_weights[mask] = 0
                return state
        elif category == 2:
            def at(state):
                state.next_batch()
                return state
        return at
        
class ActionGeneratorTravelingAgent:
    def __init__(self, graph):
        self.graph = graph
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            def at(state):
                x_dim = state.num_features
                node, feat = action // x_dim, action % x_dim
                real_idx = state.state['idx']
                node = real_idx[node]
                state.x[node,feat] = 0
                return state
                
        elif category == 1:
            def at(state):
                real_idx = state.state['edge_idx'][action]
                src,dst = real_idx[0], real_idx[1]
                state.drop_edge(src,dst)
                return state
        elif category == 2:
            def at(state):
                state.hop()
                return state
                
        return at
        
class ActionGeneratorTravelingAgentNoMaskNF:
    def __init__(self, graph):
        self.graph = graph
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            def at(state):
                real_idx = state.state['edge_idx'][action]
                src,dst = real_idx[0], real_idx[1]
                state.drop_edge(src,dst)
                return state
        elif category == 1:
            def at(state):
                state.hop()
                return state
                
        return at
        
class ActionGeneratorEnumeratingAgent:
    def __init__(self, graph):
        self.graph = graph
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            def at(state):
                x_dim = state.num_features
                node, feat = action // x_dim, action % x_dim
                node_indices = state.state['node_indices_like_edge_pairs'].reshape(-1,1).squeeze()
                node = node_indices[node]
                state.mask_nf(node, feat)
                return state
                
        elif category == 1:
            def at(state):
                real_idx = state.state['edge_indices'][action]
                src,dst = state.edge_index[:,real_idx][0], state.edge_index[:,real_idx][1]
                state.drop_edge(src,dst)
                return state
            
        elif category == 2:
            def at(state):
                state.skip()
                return state
                
        return at
    
class ActionGeneratorParallel:
    def __init__(self, graph, config):
        self.graph = graph
        self.config = config
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            def at(state):
                x_dim = state.num_features
                node, feat = action // x_dim, action % x_dim
                node_indices = state.state['node_indices_like_edge_pairs'].reshape(-1,1).squeeze()
                node = node_indices[node]
                state.mask_nf(node, feat)
                return state
                
        elif category == 1:
            def at(state):
                real_idx = state.state['edge_indices'][action]
                src,dst = state.edge_index[:,real_idx][0], state.edge_index[:,real_idx][1]
                state.drop_edge(src,dst)
                return state
            
        elif category == 2:
            def at(state):
                state.skip()
                return state
            
        elif category == 3:
            def at(state):
                state.pick_parallel_embedding(action)
                return state
            
        elif category == 4: 
            def at(state):
                state.parallel_universe_back_in_time(action)
                return state
        else:
            raise AttributeError("No action being called here.")
            
                
        return at
    
class ActionGeneratorGlobal:
    def __init__(self, graph, config):
        self.graph = graph
        self.config = config
        
    def generate_action(self, action):
        """Generates action on sampled algorithm.""" 
        category, action = action
        if category == 0:
            def at(state):
                x_dim = state.num_features
                node, feat = action // x_dim, action % x_dim
                node_indices = state.state['node_indices_like_edge_pairs'].reshape(-1,1).squeeze()
                node = node_indices[node]
                state.mask_nf(node, feat)
                return state
                
        elif category == 1:
            def at(state):
                real_idx = state.state['idx'][action]
                src,dst = state.edge_index[:,real_idx][0], state.edge_index[:,real_idx][1]
                state.drop_edge(src,dst)
                return state
            
        elif category == 2:
            def at(state):
                state.skip()
                return state
            
        elif category == 3:
            def at(state):
                state.pick_parallel_embedding(action)
                return state
            
        elif category == 4:
            def at(state):
                state.parallel_universe_back_in_time(action)
                return state
        else:
            raise AttributeError("No action being called here.")
            
                
        return at