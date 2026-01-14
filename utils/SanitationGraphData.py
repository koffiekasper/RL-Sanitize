import torch
import copy
from torch_geometric.data import Data, HeteroData
import networkx as nx
import numpy as np
from torch_geometric.utils import to_networkx, degree
import networkx as nx
import hashlib
import os
import pickle
import bisect


class SanitationGraph(Data):
    def __init__(self, node_features,
                 node_labels, edge_index,
                 edge_types=None, edge_attr=None,
                 train_mask=None, val_mask=None,
                 test_mask=None, model_forward_parameters=None):

        x, feature_slices = self._generate_x(node_features)
        super().__init__(x=x, edge_index=edge_index, edge_attr=edge_attr, y=node_labels)

        self.train_mask = self._as_bool_mask(train_mask)
        self.val_mask   = self._as_bool_mask(val_mask)
        self.test_mask  = self._as_bool_mask(test_mask)
        self.train_mask = train_mask
        self.test_mask  = test_mask 
        self.val_mask   = val_mask

        self.edge_types = edge_types
        self.edge_type  = edge_types

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model_forward_parameters = model_forward_parameters or list(node_features.keys())
        self.feat_extractor = lambda x: (None, x)
        self.feature_slices = feature_slices
        self._edge_weights = torch.ones(self.edge_index.shape[1]).to(self.device)
        self._adjustments_per_step = []

        assert self.x.dim() == 2, f"x must be 2D, got {self.x.shape}"

        self.to(self.device)
        
        self._batch_mode = False

    def revert_adjustments(self, pop=True):
        for i in reversed(range(len(self._adjustments_per_step))):
            self._refresh_state()
            adj_type, i, j, val = self._adjustments_per_step[-1]
            if pop:
                self._adjustments_per_step.pop(-1) 
            
            if adj_type == "drop_edge":
                idx = torch.where((self.edge_index[0, :] == torch.tensor(i)) & (self.edge_index[1, :] == torch.tensor(j)))[0]
                self._edge_weights[idx] = val
            elif adj_type == "mask_nf":
                self.x[i,j] = val 
            elif adj_type == "skip":
                for attr, v in val.items():
                    setattr(self, attr, v)
            elif adj_type == "pick":
                for attr, v in val.items():
                    setattr(self, attr, v)
            elif adj_type == "back":
                self._target_parallel_timeline[i:,:] = val
                self.loop_parallel_timeline()
                
    def _refresh_state(self):
        return
        
    def drop_edge(self, src, dest):
        idx = torch.where((self.edge_index[0, :] == torch.tensor(src)) & (self.edge_index[1, :] == torch.tensor(dest)))[0].to(self.device)
        if idx.numel() == 0:
            raise AttributeError("Why is it that we're dropping an edge that does not exist?")
        else:
            self._adjustments_per_step.append(("drop_edge", src, dest, self._edge_weights[idx]))
            self._edge_weights[idx] = 1e-9
     
    def mask_nf(self, node, feat):
        self._adjustments_per_step.append(("mask_nf", node, feat, self.x[node,feat].clone()))
        self.x[node,feat] = 0   
        
    def skip(self):
        st_dict = self.hop()
        self._adjustments_per_step.append(("skip", None, None, st_dict)) 
        
    def forward_params(self):
        mfp = self.model_forward_parameters
        if isinstance(mfp, (list, tuple)):
            mfp = {name: name for name in mfp}

        out = {}
        xdev = self.x.device

        for kwarg_name, attr_name in mfp.items():
            if attr_name in self.feature_slices:
                feat_view = self._feature_view(attr_name)
                if feat_view.device != xdev:
                    feat_view = feat_view.to(xdev, non_blocking=True)
                out[kwarg_name] = feat_view
            else:
                val = getattr(self, attr_name)
                if torch.is_tensor(val):
                    if val.device != xdev:
                        val = val.to(xdev, non_blocking=True)
                    if attr_name == "edge_index":
                        val = val.long()
                    if attr_name in ("edge_type", "edge_types") and val is not None:
                        val = val.long()
                out[kwarg_name] = val
        return out

    def _as_bool_mask(self, mask):
        out = torch.zeros(self.x.shape[0], dtype=bool)
        try:
            out[mask] = True
        except Exception:
            pass
        return out

    def _generate_x(self, node_features):
        fixed = {}
        for k, v in node_features.items():
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            if not torch.is_tensor(v):
                raise TypeError(f"Feature {k} must be a tensor, got {type(v)}")
            v = v.float()
            fixed[k] = v

        n = next(iter(fixed.values())).shape[0]
        for k, v in fixed.items():
            assert v.shape[0] == n, f"Feature {k} row mismatch: {v.shape[0]} != {n}"

        x = torch.cat(list(fixed.values()), dim=1)

        feature_slices = {}
        start = 0
        for k, v in fixed.items():
            end = start + v.shape[1]
            feature_slices[k] = (start, end)
            start = end

        return x, feature_slices

    def _feature_view(self, name: str) -> torch.Tensor:
        s, e = self.feature_slices[name]
        return self.x[:, s:e]


    def create_virtual_graph(self, baseline_model):
        device = self.x.device

        with torch.no_grad():
            params = self.forward_params()
            pred, (z,_) = baseline_model(**params)
            pred, z = pred.to(device), z.to(device)

            if isinstance(self.train_mask, (list, np.ndarray)):
                train_node_indices = torch.tensor(self.train_mask, dtype=torch.long, device=device)
            elif torch.is_tensor(self.train_mask) and self.train_mask.dtype == torch.bool:
                train_node_indices = torch.where(self.train_mask)[0].to(device)
            elif torch.is_tensor(self.train_mask) and self.train_mask.dtype == torch.long:
                train_node_indices = self.train_mask.to(device)
            else:
                raise TypeError(f"Unsupported train_mask type: {type(self.train_mask)}")

            incorrect_mask = (pred[train_node_indices].argmax(dim=1) != self.y[train_node_indices])
            incorrect_indices = torch.where(incorrect_mask)[0]

            if incorrect_indices.numel() == 0:
                raise ValueError("No misclassified nodes found in training set.")

            incorrect_global_indices = train_node_indices[incorrect_indices]
            correct_labels = self.y[incorrect_global_indices].to(device)

            virtual_graph = SanitationGraph(
                node_features={"dummy": torch.zeros_like(self.x[:, :1], device="cpu")},
                node_labels=self.y.clone().cpu(),
                edge_index=self.edge_index.clone().cpu(),
                edge_types=self.edge_types.clone().cpu() if self.edge_types is not None else None,
                edge_attr=None,
                train_mask=self.train_mask,
                val_mask=self.val_mask,
                test_mask=self.test_mask,
                model_forward_parameters=self.model_forward_parameters
            )
            
            virtual_graph.x = self.x.detach().to(device, non_blocking=True)
            virtual_graph.edge_index = self.edge_index.detach().to(device, non_blocking=True)
            if hasattr(self, "edge_types") and self.edge_types is not None:
                virtual_graph.edge_types = self.edge_types.detach().to(device, non_blocking=True)
                virtual_graph.edge_type = virtual_graph.edge_types
            
            virtual_graph.feature_slices = copy.copy(self.feature_slices)
            virtual_graph.feat_extractor = self.feat_extractor

            incorrect_rows = self.x[incorrect_global_indices, :].to(device, non_blocking=True)
            virtual_rows   = torch.zeros((self.num_classes, self.x.size(1)),
                                         device=device, dtype=self.x.dtype)
            appended_nodes_x = torch.cat([incorrect_rows, virtual_rows], dim=0)
            virtual_graph.x  = torch.cat([virtual_graph.x, appended_nodes_x], dim=0)

            num_original_nodes = self.x.shape[0]
            num_incorrect = incorrect_global_indices.numel()
            v_start = num_original_nodes + num_incorrect
            v_indices = torch.arange(v_start, v_start + self.num_classes,
                                     device=device, dtype=torch.long)

            dst_nodes = v_indices[correct_labels.long()]
            src_nodes = incorrect_global_indices.long()
            v_edge_index = torch.stack([src_nodes, dst_nodes], dim=0)

            virtual_graph.edge_index = torch.cat([virtual_graph.edge_index, v_edge_index], dim=1)

            if hasattr(virtual_graph, "edge_types") and virtual_graph.edge_types is not None:
                virtual_edge_types = torch.zeros(v_edge_index.shape[1], dtype=torch.long, device=device)
                virtual_graph.edge_types = torch.cat([virtual_graph.edge_types, virtual_edge_types])
                virtual_graph.edge_type = virtual_graph.edge_types  

            new_labels = torch.zeros(appended_nodes_x.shape[0], device=device, dtype=self.y.dtype)
            virtual_graph.y = torch.cat([virtual_graph.y.to(device, non_blocking=True), new_labels], dim=0)

            max_edge_idx = int(virtual_graph.edge_index.max().item())
            if max_edge_idx >= virtual_graph.x.shape[0]:
                raise ValueError(
                    f"Invalid edge index {max_edge_idx} >= num_nodes {virtual_graph.x.shape[0]}"
                )

            edge_weight_pad = virtual_graph.edge_index.size(1) - self._edge_weights.size(0)
            virtual_graph._edge_weights = torch.cat([self._edge_weights, torch.ones(edge_weight_pad)])
            params_v = virtual_graph.forward_params()
            _, (z_v,_) = baseline_model(**params_v)
            z_v = z_v[-self.num_classes:, :].reshape(-1).to(device, non_blocking=True)

        return virtual_graph, z_v
    
    def reset_state(self):
        self._edge_weights = torch.ones(self.edge_index.shape[1]).to(self.device)
        return
        

    @property
    def z(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.no_grad():
            params = self.forward_params()
            _, (self._z,self._edges_messages) = self.feat_extractor(**params)
        return self._z

    @property
    def edges_messages(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.no_grad():
            params = self.forward_params()
            _, (self._z,self._edges_messages) = self.feat_extractor(**params)
        return self._edges_messages
    
    @property
    def state(self):
        return {"z": self.z, "edge_index": self.edge_index}

    @property
    def num_nodes(self):
        return self.x.shape[0]
    
    @property
    def num_node_features(self):
        return self.x.shape[1]
    
    @property
    def num_classes(self):
        return len(self.y.unique())
    
    @property
    def num_edges(self):
        return self.edge_index.shape[1]

class SanitationGraphSampled(SanitationGraph):
    def __init__(self, node_features,
                 node_labels, edge_index,
                 edge_types=None, edge_attr=None,
                 train_mask=None, val_mask=None,
                 test_mask=None, model_forward_parameters=None, N = None, config = None):
        super().__init__(node_features,
                 node_labels, edge_index,
                 edge_types, edge_attr,
                 train_mask, val_mask,
                 test_mask, model_forward_parameters)
        self.N = N
        self.config = config
        
        self._skip_states = []
        self._restructuring = False
        
    def init_state(self):
        self.sampled_edge_indices = torch.randperm(self.num_edges)[:self.N]
        self.sampled_edge_nodes = self.edge_index[:, self.sampled_edge_indices]
        forward_params = self.forward_params() 
        _, (extracted_x,_) = self.feat_extractor(**forward_params)
        self.extracted_node_edge_features = extracted_x[self.sampled_edge_nodes, :].permute(1,0,2).reshape(self.N, -1)
        
    def reset_state(self, *args):
        self._edge_weights = torch.ones(self.edge_index.shape[1]).to(self.device)
        self._adjustments_per_step.clear()
        self._skip_states.clear()
        return
        
    @property
    def state(self): 
        if not hasattr(self, 'sampled_edge_indices'):
            self.init_state()
        return {"z": self.extracted_node_edge_features, "node_indices_like_edge_pairs": self.sampled_edge_nodes.reshape(2,-1), "idx": self.sampled_edge_indices}
    
    def update_state(self, edge_indices_index):
        self.sampled_edge_indices[self.sampled_edge_indices == edge_indices_index] = -1
        self.sampled_edge_indices[self.sampled_edge_indices > edge_indices_index] -= 1

    def hop(self):
        if self._restructuring or self._batch_mode:
            state_dict_after = self._skip_states.pop(0)
            if self._batch_mode:
                self._skip_states.append(state_dict_after)
            self.sampled_edge_indices = state_dict_after['sampled_edge_indices'].clone()
            self.sampled_edge_nodes = state_dict_after['sampled_edge_nodes'].clone()
            self.extracted_node_edge_features = state_dict_after['extracted_node_edge_features'].clone()
            if self._restructuring:
                return
            state_dict_before = self._skip_states[0]
        else: 
            state_dict_before = {"sampled_edge_indices" : self.sampled_edge_indices.clone(), 
                    "sampled_edge_nodes" : self.sampled_edge_nodes.clone(), 
                    "extracted_node_edge_features": self.extracted_node_edge_features.clone()}
           
            self.sampled_edge_indices = torch.randperm(self.num_edges)[:self.N]
            self.sampled_edge_nodes = self.edge_index[:, self.sampled_edge_indices]
            forward_params = self.forward_params() 
            _, (extracted_x,_) = self.feat_extractor(**forward_params)
            self.extracted_node_edge_features = extracted_x[self.sampled_edge_nodes, :].permute(1,0,2).reshape(self.N, -1)
        
            state_dict_after = {"sampled_edge_indices" : self.sampled_edge_indices.clone(), 
                    "sampled_edge_nodes" : self.sampled_edge_nodes.clone(), 
                    "extracted_node_edge_features": self.extracted_node_edge_features.clone()}
        
            self._skip_states.append(state_dict_after)
        
        return state_dict_before
    
class SanitationGraphTravelingAgent(SanitationGraph):
    def __init__(self, node_features,
                 node_labels, edge_index,
                 edge_types=None, edge_attr=None,
                 train_mask=None, val_mask=None,
                 test_mask=None, model_forward_parameters=None, 
                 N_state = None, N_hop = None,
                 path = 'Eulerian', config = None):
        super().__init__(node_features,
                 node_labels, edge_index,
                 edge_types, edge_attr,
                 train_mask, val_mask,
                 test_mask, model_forward_parameters)
        self.N_state = N_state
        self.N_hop = N_hop 
        self.config = config
        assert N_state >= N_hop
        
        self._md5 = self._compute_md5() 

        self._path_type = path
        self._path = None
        self._path_idx_offsets = None
        self._state_i = None
        self._removed_edges = None
        self._masked_features = None
        self._init_path()
        self.reset_state()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def reset_state_i(self):
        self._state_i = int(torch.randint(low=0, high=max(1, self._global_len), size=(1,)).item())
        print(self._state_i)
        
    def _init_path(self):
        file_path = os.path.join("./pickled_files", f"{self._path_type + self._md5}.path")

        if os.path.isfile(file_path):
            with open(file_path, "rb") as f:
                self._path, self._path_idx_offsets = pickle.load(f)
        else:
            if self._path_type == 'Eulerian':
                self._path = self.eulerian_paths()

            elif self._path_type.lower() == 'bfs':
                self._path = self.bfs_paths()

            else:
                raise ValueError(f"Unknown path type: {self._path_type}")

            self._path_idx_offsets = []
            off = 0
            for path in self._path:
                self._path_idx_offsets.append(off)
                off += len(path)

            with open(file_path, "wb") as f:
                pickle.dump((self._path, self._path_idx_offsets), f)

        self._component_lengths = [len(p) for p in self._path]
        self._global_len = sum(self._component_lengths)

        if self._global_len == 0:
            raise ValueError(f"{self._path_type} path generation produced zero edges.")

    def reset_state(self):
        self._removed_edges = []
        self._masked_features = []
        self.reset_state_i()
        
    @property
    def state(self):
        si = int(self._state_i)
        offsets = self._path_idx_offsets

        comp_idx = bisect.bisect_right(offsets, si) - 1
        comp_idx = max(0, min(comp_idx, len(self._path) - 1))

        comp = self._path[comp_idx]
        comp_start = offsets[comp_idx]
        inner_i = si - comp_start

        if len(comp) == 0:
            raise ValueError(f"Empty Eulerian component at index {comp_idx}.")

        inner_i = min(inner_i, len(comp) - 1)

        end_i = min(inner_i + self.N_state, len(comp))
        path_slice = comp[inner_i:end_i]
        
        edge_messages = None
        if len(path_slice) < self.N_state:
            need = self.N_state - len(path_slice)
            extra_edges = []
        
            next_comp = (comp_idx + 1) % len(self._path)
        
            while need > 0:
                nxt = self._path[next_comp]
        
                if len(nxt) == 0:
                    next_comp = (next_comp + 1) % len(self._path)
                    continue
        
                take = min(len(nxt), need)
                extra_edges.extend(nxt[:take])
        
                need -= take
                next_comp = (next_comp + 1) % len(self._path)
        
            path_slice += extra_edges

        z = self.z
        all_edge_messages = self.edges_messages
        if all_edge_messages is not None:
            all_edge_messages = torch.cat(all_edge_messages, dim=1)
            if not hasattr(self, "_edge_to_index"):
                edge_idx_map = {}
                srcs = self.edge_index[0].tolist()
                dsts = self.edge_index[1].tolist()
                for i, (s, d) in enumerate(zip(srcs, dsts)):
                    edge_idx_map[(s, d)] = i
                self._edge_to_index = edge_idx_map
            else:
                edge_idx_map = self._edge_to_index
        
            msg_list = []
            for (src, dst) in path_slice:
                if (src, dst) in edge_idx_map:
                    idx = edge_idx_map[(src, dst)]
                    msg_list.append(all_edge_messages[idx])
                else:
                    msg_list.append(torch.zeros_like(all_edge_messages[0]))
        
            edge_messages = torch.stack(msg_list, dim=0)
        
        state_path = torch.tensor([dst for (src, dst) in path_slice])
        src_path   = torch.tensor([src for (src, dst) in path_slice])

        z_dest = z[state_path, :]
        z_src  = z[src_path, :]
        z_edges = torch.cat((z_dest, z_src), dim=1)

        edges_status = torch.tensor([0 if edge in self._removed_edges else 1 for edge in path_slice]).to(self.device)

        z_edges = (z_edges.permute(1, 0) * edges_status).permute(1, 0)
        
        def get_edge_index_indices(p):
            idxs = []
            for (src, dst) in p:
                matches = torch.where(
                    (self.edge_index[0] == src) &
                    (self.edge_index[1] == dst)
                )[0]
        
                if len(matches) == 0:
                    matches = torch.where(
                        (self.edge_index[0] == dst) &
                        (self.edge_index[1] == src)
                    )[0]
        
                if len(matches) == 0:
                    raise ValueError(f"Edge ({src},{dst}) not found in edge_index.")
        
                idxs.append(int(matches[0].item()))
        
            return torch.tensor(idxs, device=self.device)
        
        edge_indices = get_edge_index_indices(path_slice) 
        
        return {
            "z": z_dest,
            "idx": edge_indices,
            "edges_status": edges_status,
            "z_edges": z_edges,
            "node_indices_like_edge_pairs": torch.stack([src_path, state_path], dim=1),
            "edges_messages": edge_messages
        }
        
    def eulerian_paths(self):
        G = to_networkx(self, to_undirected=True) 
        components = [G.subgraph(c).copy() for c in nx.connected_components(G)]
        all_paths = []
        for i, comp in enumerate(components):
            if nx.is_eulerian(comp):
                path = list(nx.eulerian_circuit(comp))
            elif nx.has_eulerian_path(comp):
                path = list(nx.eulerian_path(comp))
            else:
                path = list(nx.eulerian_circuit(nx.eulerize(comp)))
            all_paths.append(path)
        return all_paths

    def bfs_paths(self):
        G = to_networkx(self, to_undirected=True)
    
        components = [G.subgraph(c).copy() for c in nx.connected_components(G)]
        all_paths = []
    
        for comp in components:
            if len(comp.nodes) == 0:
                all_paths.append([])
                continue
    
            start_node = min(comp.nodes)
            bfs_edges = list(nx.bfs_edges(comp, source=start_node))
            comp_path = [(int(u), int(v)) for (u, v) in bfs_edges]
            all_paths.append(comp_path)
    
        return all_paths

    
    def hop(self):
        if self._global_len == 0:
            return
        state_i_before = self._state_i
        self._state_i = int((int(self._state_i) + self.N_hop) % self._global_len)
        return {"_state_i" : state_i_before}
        
    def _compute_md5(self):
        edge_idx_f = self.edge_index.flatten().to(self.device)
        x_flatten = self.x.flatten().to(self.device)
        hash_input = torch.concat((edge_idx_f, x_flatten)).cpu().numpy().tobytes()
        return hashlib.md5(hash_input).hexdigest()
 
class SanitationGraphParallelUniverse(SanitationGraph):
    def __init__(self, node_features,
                 node_labels, edge_index,
                 edge_types=None, edge_attr=None,
                 train_mask=None, val_mask=None,
                 test_mask=None, model_forward_parameters=None, 
                 config = None, baseline=None):
        super().__init__(node_features,
                 node_labels, edge_index,
                 edge_types, edge_attr,
                 train_mask, val_mask,
                 test_mask, model_forward_parameters)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.feat_extractor = baseline
        
        self.N_state = config.parallel_n_state 
        
        self._parallel_time = 0
        self._parallel_horizon = config.parallel_n_horizon
        self._target_parallel_timeline = torch.zeros((self._parallel_horizon), self.config.z_dim)
        self._parallel_representations = torch.zeros(self.num_nodes, self.config.z_dim)
        self._target_idx = None
        
        self.mode = 'train'
        
        self._state_i = 0
        self._adjustments_per_step = []
        self.reset_state()
        
    
    def iterate_state_i(self):
        self._state_i = (self._state_i + 1) % self.train_mask.sum().item()
        
    def reset_state(self, parallel_only = False):
        old_state = {
            "_edge_weights" : self._edge_weights.clone(), 
            "_state_i"  : torch.tensor(self._state_i).clone().item(),
            "_target_parallel_timeline" : self._target_parallel_timeline.clone(),
            "_parallel_time" : torch.tensor([self._parallel_time]).clone().item()
            } 

        self._edge_weights = torch.ones(self.edge_index.shape[1]).to(self.device)
        self.iterate_state_i() 
        self.revert_adjustments(pop = not parallel_only) 
        self._target_parallel_timeline = self._target_parallel_timeline.zero_()

        self._parallel_time = 0
        if not parallel_only:
            self._parallel_representations = self._parallel_representations.zero_()
            self._adjustments_per_step.clear()
            
        return old_state
        
    def parallel_tick(self):
        self._parallel_time += 1
        if self._parallel_time >= self._parallel_horizon - 1:
            self.reset_state(True)
            
    def loop_parallel_timeline(self):
        if self._parallel_time < self._parallel_horizon:
            for i in range(self._parallel_time + 1, self._parallel_horizon):
                j = i % (self._parallel_time + 1)
                self._target_parallel_timeline[i,:] = self._target_parallel_timeline[j,:].clone()
            
    def _refresh_state(self):
        state = self.state
        return
            
    @property
    def state(self):
        target_node_idx = self._state_i
        if self.mode == 'train':
            target_node_idx = self.train_mask.argwhere().flatten()[target_node_idx].item()
            self._target_idx = target_node_idx
        target_node_edge_indices = torch.where((self.edge_index[0, :] == torch.tensor(target_node_idx)) | (self.edge_index[1, :] == torch.tensor(target_node_idx)))[0].to(self.device)
        if target_node_edge_indices.numel() < self.N_state:
            repeats = (self.N_state + len(target_node_edge_indices) - 1) // len(target_node_edge_indices)   
            target_node_edge_indices = target_node_edge_indices.repeat(repeats)[:self.N_state]
        elif target_node_edge_indices.numel() > self.N_state: 
            target_node_edge_indices = target_node_edge_indices[:self.N_state]

        node_indices_from_edge_index = self.edge_index[:,target_node_edge_indices]
        node_indices_src = node_indices_from_edge_index[0,:]
        node_indices_dst = node_indices_from_edge_index[1,:] 
    
        z = self.z
        if type(z) == tuple:
            z, _ = z
        self._target_parallel_timeline[self._parallel_time,:] = z[target_node_idx,:]
        self.loop_parallel_timeline()
        
        node_embeddings_src = z[node_indices_src,:]
        node_embeddings_dst = z[node_indices_dst,:]
        node_embeddings_like_edge_pairs = torch.cat([node_embeddings_src,node_embeddings_dst], dim=1)

        edge_weights = self._edge_weights[target_node_edge_indices] 

        deg = degree(self.edge_index.view(-1), self.num_nodes)
        degree_src = deg[node_indices_src]
        degree_dst = deg[node_indices_dst]
        
        return {
            "edge_weights": edge_weights,
            "z_edges": node_embeddings_like_edge_pairs,
            "node_indices_like_edge_pairs": node_indices_from_edge_index,
            "idx" : target_node_edge_indices,
            "degree_src": degree_src,
            "degree_dst": degree_dst,
            "target_parallel_timeline": self._target_parallel_timeline.clone()
        }
        
    
    def pick_parallel_embedding(self, t):
        z = self._target_parallel_timeline[t,:].clone()
        st_dict = self.reset_state(True)
        st_dict['_parallel_representations'] = self._parallel_representations.clone()
        self._parallel_representations[self._state_i,:] = z
        self._adjustments_per_step.append(("pick", torch.tensor(t).clone().item(), None, st_dict))
        
    def parallel_universe_back_in_time(self, t):
        if type(t) == torch.Tensor:
            t = t.item()
         
        z = self._target_parallel_timeline[t:,:].clone()
        self._adjustments_per_step.append(("back", t, None, z))
        self._target_parallel_timeline[t:,:] = 0
        self._parallel_time = t
        self.loop_parallel_timeline()
    
    def clone(self):
        new = super().clone()
        new.config = self.config
        new.feat_extractor = self.feat_extractor
        new.N_state  = self.N_state
        new._state_i = self._state_i
        new._target_idx = self._target_idx
        new._parallel_time = self._parallel_time
        new._parallel_horizon = self._parallel_horizon
        new._target_parallel_timeline = self._target_parallel_timeline.clone()
        new._parallel_representations = self._parallel_representations.clone()
        new._adjustments_per_step = list(self._adjustments_per_step)
        new._edge_weights = self._edge_weights.clone()
        new.x = self.x.clone()
        return new
 
    def hop(self):
        st = self.reset_state(True)
        self._state_i = int((int(self._state_i) + 1) % self.train_mask.sum().item())
        return st
        
    def set_clusters(self, edge_index_clusters):
        self._clusters = edge_index_clusters
        
    