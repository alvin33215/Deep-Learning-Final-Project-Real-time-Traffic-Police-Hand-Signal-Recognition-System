import os
import glob
import json
import numpy as np
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib.pyplot as plt


# =============================
# 固定類別順序（重要）
# =============================
class_names = [
    "all_stop",
    "front_back_stop",
    "front_stop",
    "rightside_rightturn",
    "leftside_leftturn",
    "clear",
]
cls2id = {c: i for i, c in enumerate(class_names)}


# =============================
# Config
# =============================
@dataclass
class CFG:
    root: str = "data/clip_video"
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # data
    feat_key: str = "feat"      # (T,6,5)
    max_len: int = 150          # 5s @ 30fps
    pad_value: float = 0.0

    # training
    batch_size: int = 32
    lr: float = 1e-5
    weight_decay: float = 1e-4
    epochs: int = 200

    # ====== 固定步數降學習率（StepLR）======
    lr_step: int = 100          # 每 100 個 epoch 降一次學習率
    lr_gamma: float = 0.1       # 每次乘上 0.1
    # ======================================

    # model
    hidden: int = 512
    layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = False

    test_size: float = 0.1

    # outputs
    out_dir: str = "checkpoints"
    curve_png: str = "learning_curve_2.png"
    cm_png: str = "confusion_matrix_2.png"


def set_seed(seed):
    """固定隨機種子，讓訓練結果較可重現"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================
# Dataset
# =============================
class PoseSeqDataset(Dataset):
    def __init__(self, paths, labels, max_len):
        self.paths = paths
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = np.load(self.paths[idx], allow_pickle=True)
        x = data["feat"].astype(np.float32)  # (T,6,5)
        T = x.shape[0]
        x = x.reshape(T, -1)                 # (T,30)
        y = self.labels[idx]
        return x, y


def collate_fn(batch, max_len):
    """把不同長度序列 pad 到同一長度，並回傳 lengths 供 LSTM pack 使用"""
    xs, ys = zip(*batch)
    lengths = [min(x.shape[0], max_len) for x in xs]
    B = len(xs)
    D = xs[0].shape[1]

    x_pad = np.zeros((B, max_len, D), dtype=np.float32)
    for i, x in enumerate(xs):
        L = lengths[i]
        x_pad[i, :L] = x[:L]

    return (
        torch.from_numpy(x_pad),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
    )


# =============================
# Model
# =============================
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden, num_classes, layers, dropout, bidirectional):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x, lengths):
        # 用 pack_padded_sequence 避免 pad 部分影響 LSTM 計算
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)

        # 取最後一層 hidden state 作分類
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h = h_n[-1]

        return self.fc(h)


# =============================
# Load data paths
# =============================
def collect_paths(root):
    """依 class_names 的固定順序收集資料路徑與 label"""
    paths = []
    labels = []
    for cname in class_names:
        class_dir = os.path.join(root, cname)
        files = sorted(glob.glob(os.path.join(class_dir, "*.npz")))
        for f in files:
            paths.append(f)
            labels.append(cls2id[cname])
    assert len(paths) > 0, "No training data found"
    return paths, labels


# =============================
# Train / Eval
# =============================
def train_epoch(model, loader, opt, criterion, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    for x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x, lengths)
        loss = criterion(logits, y)
        loss.backward()

        # 防止梯度爆炸
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        opt.step()

        loss_sum += loss.item() * y.size(0)
        total += y.size(0)
        correct += (logits.argmax(1) == y).sum().item()

    return loss_sum / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    ys, ps = [], []

    for x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)
        logits = model(x, lengths)
        loss = criterion(logits, y)

        loss_sum += loss.item() * y.size(0)
        total += y.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()

        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())

    return (
        loss_sum / total,
        correct / total,
        np.concatenate(ys) if ys else np.array([]),
        np.concatenate(ps) if ps else np.array([]),
    )


# =============================
# Plot helpers（補回來）
# =============================
def plot_learning_curve(out_path, history):
    """
    繪製 learning curve：
    1) loss 曲線（train/val）
    2) accuracy 曲線（train/val）
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    # Loss curve
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Learning Curve (Loss)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    # Acc curve
    out_path2 = out_path.replace(".png", "_acc.png")
    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Learning Curve (Accuracy)")
    plt.tight_layout()
    plt.savefig(out_path2)
    plt.close()

    return out_path, out_path2


def plot_confusion_matrix(out_path, cm, labels):
    """繪製 confusion matrix 圖（含數字標註）"""
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    # 標數字
    thresh = cm.max() * 0.6 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


# =============================
# Main
# =============================
def main():
    cfg = CFG()
    cfg.device = torch.device(cfg.device)
    print("Using device:", cfg.device)
    set_seed(cfg.seed)

    os.makedirs(cfg.out_dir, exist_ok=True)

    paths, labels = collect_paths(cfg.root)

    X_tr, X_te, y_tr, y_te = train_test_split(
        paths, labels, test_size=cfg.test_size, stratify=labels, random_state=cfg.seed
    )

    train_ds = PoseSeqDataset(X_tr, y_tr, cfg.max_len)
    test_ds = PoseSeqDataset(X_te, y_te, cfg.max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, cfg.max_len),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, cfg.max_len),
    )

    model = LSTMClassifier(
        input_dim=30,
        hidden=cfg.hidden,
        num_classes=len(class_names),
        layers=cfg.layers,
        dropout=cfg.dropout,
        bidirectional=cfg.bidirectional,
    ).to(cfg.device)

    # class weight（避免 clear 類別過多）
    counts = np.bincount(y_tr, minlength=len(class_names))
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(cfg.device)
    )

    # Optimizer
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # ====== 固定步數降學習率（StepLR）======
    # 每 lr_step 個 epoch，learning rate *= lr_gamma
    scheduler = torch.optim.lr_scheduler.StepLR(
        opt,
        step_size=cfg.lr_step,
        gamma=cfg.lr_gamma,
    )
    # ======================================

    best_acc = 0.0
    best_ckpt_path = os.path.join(cfg.out_dir, "lstm_2.pt")

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for ep in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, opt, criterion, cfg.device)
        te_loss, te_acc, y_true, y_pred = eval_epoch(
            model, test_loader, criterion, cfg.device
        )

        # ====== 每個 epoch 結束後更新 learning rate ======
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        # ==================================================

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(te_loss)
        history["val_acc"].append(te_acc)

        print(
            f"Epoch {ep:03d} | "
            f"LR {current_lr:.2e} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
            f"val loss {te_loss:.4f} acc {te_acc:.3f}"
        )

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "class_names": class_names,
                    "cls2id": cls2id,
                    "cfg": cfg.__dict__,
                },
                best_ckpt_path,
            )

    # 1) 畫 Learning Curve（loss + acc）
    curve_path = os.path.join(cfg.out_dir, cfg.curve_png)
    loss_png, acc_png = plot_learning_curve(curve_path, history)
    print("Saved learning curves:", loss_png, acc_png)

    # 2) 用最佳模型重新在 test set 產生 confusion matrix（避免最後 epoch 不是最佳）
    ckpt = torch.load(best_ckpt_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])
    te_loss, te_acc, y_true, y_pred = eval_epoch(
        model, test_loader, criterion, cfg.device
    )

    print("\nBest test accuracy:", te_acc)
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)

    # 3) 畫 confusion matrix 圖
    cm_path = os.path.join(cfg.out_dir, cfg.cm_png)
    plot_confusion_matrix(cm_path, cm, class_names)
    print("Saved confusion matrix:", cm_path)

    # 4) 也把 classes 存檔
    with open(os.path.join(cfg.out_dir, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"class_names": class_names, "cls2id": cls2id},
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
