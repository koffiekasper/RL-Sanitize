import torch
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

import torch
import torch.nn.functional as F

def train(model, data, optimizer, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    data = data.to(device)

    best_val_acc = 0
    
    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        forward_params = data.forward_params()
        out, _ = model(**forward_params)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        if epoch % 1 == 0: 
            model.eval() 
            with torch.no_grad():
                out, _ = model(**forward_params)
                pred = out.argmax(dim=1)
                train_correct = (pred[data.train_mask] == data.y[data.train_mask]).sum()
                train_acc = int(train_correct) / int(data.train_mask.sum())
                val_correct = (pred[data.val_mask] == data.y[data.val_mask]).sum()
                val_acc = int(val_correct) / int(data.val_mask.sum())
                test_correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
                test_acc = int(test_correct) / int(data.test_mask.sum())
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                print(f'Epoch: {epoch:02d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}')

    print("Training finished.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    return model


def eval(model, data, mask, return_dict = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    data.to(device)

    mask_y = mask
    model.eval()

    with torch.no_grad():
        forward_params = data.forward_params()
        logits = model(**forward_params)[0]
        pred = logits.argmax(dim=1)
        
        y_true = data.y[mask_y].cpu()
        y_pred = pred[mask_y].cpu()

        correct = (y_pred == y_true).sum().item()
        total = y_true.shape[0]
        acc = correct / total

        precision = precision_score(y_true, y_pred, average='macro')
        recall    = recall_score(y_true, y_pred, average='macro')
        f1        = f1_score(y_true, y_pred, average='macro')

        probs = logits[mask_y].softmax(dim=1).cpu()
        try:
            auc = roc_auc_score(y_true, probs[:, 1])
        except ValueError:
            auc = float('nan')
    if return_dict:
        return {
            "acc": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc,
        }
    return acc

def eval_softmax(model, data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        forward_params = data.forward_params()
        pred, _ = model(**forward_params)
        correct_labels = data.y
        scores = torch.gather(pred, 1, correct_labels.unsqueeze(1)).T

    del forward_params, pred, correct_labels
    torch.cuda.empty_cache()
    return scores.squeeze()
