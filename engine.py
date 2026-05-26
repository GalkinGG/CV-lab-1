import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from tqdm import tqdm


def _make_optimizer(model, cfg):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                               weight_decay=cfg["weight_decay"], nesterov=True)
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                 weight_decay=cfg["weight_decay"])
    raise ValueError(f"Неизвестный оптимизатор: {cfg['optimizer']}")


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    all_true, all_pred = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_pred.append(logits.argmax(1).cpu().numpy())
        all_true.append(labels.cpu().numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return total_loss / n, f1, y_true, y_pred


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss, n = 0.0, 0
    all_true, all_pred = [], []
    # disable=None -> прогресс-бар показывается только в интерактивном терминале,
    # а при записи в файл/лог не засоряет вывод.
    for images, labels in tqdm(loader, leave=False, desc="train", disable=None):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_pred.append(logits.detach().argmax(1).cpu().numpy())
        all_true.append(labels.cpu().numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return total_loss / n, f1


def fit(model, train_loader, val_loader, cfg, device,
        class_weights=None, model_name="model"):
    model = model.to(device)
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    optimizer = _make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": [], "lr": []}
    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_f1 = train_one_epoch(model, train_loader, criterion,
                                         optimizer, device, scaler)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(val_f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        flag = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            flag = "  <- best (val_f1)"
        print(f"[{model_name}] epoch {epoch:02d}/{cfg['epochs']} | "
              f"train_loss={tr_loss:.4f} train_f1={tr_f1:.4f} | "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f}{flag}")

    return history, best_state, best_val_f1
