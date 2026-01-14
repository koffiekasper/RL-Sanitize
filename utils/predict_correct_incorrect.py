import torch
import torch.nn as nn
import torch.nn.functional as F
from baselines.gcn import GCN_Extract_Msg
import torch
from utils.SanitationGraphData import SanitationGraph
from torch_geometric.datasets import Planetoid, WikiCS
import torch_geometric.transforms as T
from utils.traintest import train, eval
from torch.utils.data import Dataset, DataLoader

class MLP3Layer(nn.Module):
    def __init__(self, z_dim, hidden_dim1, hidden_dim2):
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class TrainTester:
    def __init__(self, baseline_gcn, san_graph):
        self.baseline_gcn = baseline_gcn 
        self.san_graph = san_graph
        with torch.no_grad():
            params = self.san_graph.forward_params()
            self.softmax_out, (self.z, _) = self.baseline_gcn(**params)
        pred = torch.argmax(self.softmax_out, dim=1)
        self.correct_pred_y = (pred == san_graph.y).int()
        
        self.d_train = MyDataset(self.z[san_graph.train_mask], self.correct_pred_y[san_graph.train_mask])
        self.d_test = MyDataset(self.z[san_graph.test_mask], self.correct_pred_y[san_graph.test_mask])
        self.d_val = MyDataset(self.z[san_graph.val_mask], self.correct_pred_y[san_graph.val_mask]) 
        self.loader_train = DataLoader(self.d_train, batch_size=32, shuffle=True)
        self.loader_test = DataLoader(self.d_test, batch_size=32, shuffle=True)
        self.loader_val = DataLoader(self.d_val, batch_size=32, shuffle=True)

        
    def train(self, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        EPOCHS = 20

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0

            for batch_X, batch_y in self.d_train:
                optimizer.zero_grad()

                logits = model(batch_X) 
                loss = criterion(logits, batch_y.long()) 

                loss.backward() 
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(self.d_train)
            print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")
        return model
    
    def eval(self, model):
        model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        criterion = nn.CrossEntropyLoss()
        
        loaders = [self.loader_test, self.loader_val]
        for dataloader in loaders:
            with torch.no_grad():
                for X, y in dataloader:
                    logits = model(X)
                    loss = criterion(logits, y.long())
                    total_loss += loss.item()

                    preds = torch.argmax(logits, dim=1)

                    correct += (preds == y).sum().item()
                    total += y.size(0)

            avg_loss = total_loss / len(dataloader)
            accuracy = correct / total

            print(avg_loss, accuracy)
