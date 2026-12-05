import copy
import json

import torch

def pick_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def fit(model, train_loader, batch_loss, validation_score, epochs, learning_rate, weight_decay=1e-4, patience=1, history_path=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    best_score, best_state, epochs_without_improvement = float("-inf"), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, num_batches = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = batch_loss(model, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score = validation_score(model)
        history.append({"epoch": epoch, "train_loss": total_loss / max(num_batches, 1), "val_score": score})
        print(f"epoch: {epoch}, train_loss: {history[-1]['train_loss']}, val_score: {score}")
        if score > best_score:
            best_score, best_state, epochs_without_improvement = score, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if history_path is not None:
        save_history(history_path, history)
    return history

def save_history(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))
