
import argparse, os, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import SGD, Adam, Adagrad, RMSprop
try:
    from torch.optim import NAdam
except Exception:
    NAdam = None

import wandb

from vgg6 import VGG6
from data import get_cifar10

OPTIMIZERS = ["sgd", "sgdnesterov", "adam", "adagrad", "rmsprop", "nadam"]

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_optimizer(name, params, lr, momentum=0.9, weight_decay=5e-4):
    name = name.lower()
    if name == "sgd":
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "sgdnesterov":
        return SGD(params, lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adagrad":
        return Adagrad(params, lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return RMSprop(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "nadam":
        if NAdam is None:
            raise ValueError("NAdam not available in this PyTorch version")
        return NAdam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {name}")

def accuracy(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def train_one_epoch(model, loader, optimizer, device, epoch, scaler=None):
    model.train()
    running_loss, running_acc = 0.0, 0.0
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        acc = accuracy(logits.detach(), y)
        running_loss += loss.item()
        running_acc += acc
    n = len(loader)
    return running_loss / n, running_acc / n

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    running_loss, running_acc = 0.0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = accuracy(logits, y)
        running_loss += loss.item()
        running_acc += acc
    n = len(loader)
    return running_loss / n, running_acc / n

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--activation", type=str, default="relu", help="relu|sigmoid|tanh|silu|gelu")
    p.add_argument("--optimizer", type=str, default="sgd", choices=OPTIMIZERS)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    # Accept --use_augment, --use_augment=True or --use_augment=False from W&B
    p.add_argument(
        "--use_augment",
        nargs='?',
        const=True,
        default=False,
        type=lambda x: str(x).lower() in ("true", "1", "yes")
    )
    p.add_argument("--project", type=str, default="cs6886-vgg6-cifar10")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--no_wandb", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_cifar10(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=2,
        val_split=5000,
        use_augment=args.use_augment
    )

    model = VGG6(activation=args.activation, dropout=args.dropout).to(device)

    optimizer = build_optimizer(args.optimizer, model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    os.makedirs(args.save_dir, exist_ok=True)
    run = None
    if not args.no_wandb:
        run = wandb.init(project=args.project, name=args.name,
            config=dict(
                activation=args.activation, optimizer=args.optimizer, batch_size=args.batch_size,
                epochs=args.epochs, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
                dropout=args.dropout, seed=args.seed, use_augment=args.use_augment
            )
        )
        wandb.watch(model, log="all", log_freq=100)

    best_val_acc, best_path = 0.0, None
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, epoch, scaler=scaler)
        val_loss, val_acc = evaluate(model, val_loader, device) if val_loader is not None else (float("nan"), float("nan"))
        scheduler.step()

        logs = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        if run is not None:
            wandb.log(logs, step=epoch)

        if val_loader is not None and val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(args.save_dir, f"vgg6_best_{args.activation}_{args.optimizer}.pt")
            torch.save({"model": model.state_dict(), "config": vars(args), "val_acc": val_acc}, best_path)

        print(f"[{epoch:03d}/{args.epochs}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={logs['lr']:.5f}")

    # Final test accuracy
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"TEST: loss={test_loss:.4f} acc={test_acc:.4f}")
    if run is not None:
        wandb.summary["test_acc"] = test_acc
        wandb.finish()

    # Save final checkpoint
    final_path = os.path.join(args.save_dir, f"vgg6_final_{args.activation}_{args.optimizer}.pt")
    torch.save({"model": model.state_dict(), "config": vars(args), "test_acc": test_acc}, final_path)
    print(f"Saved final checkpoint to: {final_path}")
    if best_path:
        print(f"Best (by val_acc) checkpoint: {best_path} (val_acc={best_val_acc:.4f})")

if __name__ == "__main__":
    main()
