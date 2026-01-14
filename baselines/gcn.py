import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.datasets import Planetoid 
from torch import nn

class GCN(torch.nn.Module):
    def __init__(self, nodeDim, dataset, nodeRepLayer):
        super().__init__()
        self.c1 = GCNConv(dataset.num_node_features, nodeDim)
        self.c2 = GCNConv(nodeDim, nodeDim)
        self.c3 = GCNConv(nodeDim, dataset.num_classes)
        self.nodeRepLayer = nodeRepLayer
        self.dropout = 0.8
        
    def forward(self, x, edge_index, edge_weights = None):
        x = self.c1(x,edge_index, edge_weight=edge_weights)
        x1 = F.relu(x)
        x2 = F.dropout(x1, self.dropout, training=self.training)
        x2 = self.c2(x2, edge_index, edge_weight=edge_weights)
        x2 = F.relu(x2)
        x  = F.dropout(x2, self.dropout, training=self.training)
        x = self.c3(x, edge_index, edge_weight = edge_weights)
        
        if self.nodeRepLayer == 1:
            z = x1
        elif self.nodeRepLayer == 2:
            z = x2
        
        return F.softmax(x, dim=1),(F.normalize(z), None)
    
class GCN_Parallel_Universe(torch.nn.Module):
    def __init__(self, nodeDim, dataset, nodeRepLayer):
        super().__init__()
        self.c1 = GCNConv(dataset.num_node_features, nodeDim)
        self.c2 = GCNConv(nodeDim, nodeDim)
        self.c3 = GCNConv(nodeDim, nodeDim)
        self.linear_output=nn.Sequential(
            nn.Linear(nodeDim,dataset.num_classes),
        )
        self.nodeRepLayer = nodeRepLayer
        self.dropout = 0.8
        
    def forward(self, x, edge_index, edge_weights = None, parallel_mappings = None):
        x = self.c1(x,edge_index, edge_weight=edge_weights)
        x1 = F.relu(x)
        x2 = F.dropout(x1, self.dropout, training=self.training)
        x2 = self.c2(x2, edge_index, edge_weight=edge_weights)
        x2 = F.relu(x2)
        
        x  = F.dropout(x2, self.dropout, training=self.training)
        x = self.c3(x, edge_index, edge_weight = edge_weights)
        
        if self.nodeRepLayer == 1:
            z = x1
        elif self.nodeRepLayer == 2:
            z = x2
        z = x.clone()
        
        if parallel_mappings is not None:
            mask = (parallel_mappings != 0)
            parallel_nodes = (mask.sum(dim=1) != 0).argwhere().squeeze()
            mask[parallel_nodes,:] = True
            if mask.dim() == 1:
                mask = mask.unsqueeze(-1)

            x = torch.where(mask, parallel_mappings, x) 
        
        x = self.linear_output(x) 
         
        return F.softmax(x, dim=1),(F.normalize(z), None)
    
class GCN_Extract_Msg(torch.nn.Module):
    def __init__(self, nodeDim, dataset, nodeRepLayer, config):
        super().__init__()
        self.c1 = GCNConv(dataset.num_node_features, nodeDim)
        self.c2 = GCNConv(nodeDim, nodeDim)
        self.c3 = GCNConv(nodeDim, dataset.num_classes)
        self.nodeRepLayer = nodeRepLayer
        self.dropout = 0.8
        self.track_messages = config.algorithm == "TravelingAgentContextEncoder_Msg"
        
    def forward(self, x, edge_index, edge_weights = None):
        messages = []
        messages.append(self.extract_edge_traffic(x,self.c1, edge_index, edge_weights))
        x = self.c1(x,edge_index, edge_weight=edge_weights)
        
        x1 = F.relu(x)
        messages.append(self.extract_edge_traffic(x1,self.c2, edge_index, edge_weights))
        x2 = F.dropout(x1, self.dropout, training=self.training)
        x2 = self.c2(x2, edge_index, edge_weight=edge_weights)
        x2 = F.relu(x2)
        messages.append(self.extract_edge_traffic(x2,self.c3, edge_index, edge_weights))
        x  = F.dropout(x2, self.dropout, training=self.training)
        x = self.c3(x, edge_index, edge_weight = edge_weights)
        
        if self.nodeRepLayer == 1:
            z = x1
        elif self.nodeRepLayer == 2:
            z = x2
        
        return F.softmax(x, dim=1),(F.normalize(z),messages)
    
    def extract_edge_traffic(self, x, conv, edge_index, edge_weights):
        if not self.track_messages:
            return torch.tensor([])
        W = conv.lin.weight
        x_proj = x @ W.T
        r,c = edge_index
        
        deg = torch.bincount(r, minlength=x.size(0))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        norm = deg_inv_sqrt[r] * deg_inv_sqrt[c] * edge_weights
        
        x_src = x_proj[r]
        
        messages = norm.unsqueeze(1) * x_src
        
        return messages