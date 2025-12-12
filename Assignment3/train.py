import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import wandb  # remove if you don't want wandb

from models.mobilenetv2_cifar import mobilenetv2_cifar10
from utils.data import get_cifar10_loaders
from utils.metrics import accuracy
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV2 on CIFAR-10 (pretrained)")

    # Data / IO
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_path", type=str, default="./checkpoints/mobilenetv2_finetuned.pth")
    parser.add_argument("--num_workers", type=int, default=4)

    # Training
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    # Optimizer
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--nesterov", action="store_true")

    # LR Scheduler
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["none", "multistep", "cosine"])
    parser.add_argument("--milestones", type=int, nargs="*", default=[15, 25])
    parser.add_argument("--gamma", type=float, default=0.1)

    # Pretrained flag
    parser.add_argument("--pretrained", action="store_true")

    # WandB
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="cs6686_mobilenet_cifar10")
    parser.add_argument("--wandb_entity", type=str, default="cs24m512-iit-madras")

    return parser.parse_args()


def build_optimizer(model, args):
    if args.optimizer == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=args.nesterov,
        )
    else:
        return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def build_scheduler(optimizer, args):
    if args.lr_scheduler == "none":
        return None
    elif args.lr_scheduler == "multistep":
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)
    elif args.lr_scheduler == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            _, preds = logits.max(1)
            correct += preds.eq(y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, running_acc = 0.0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        acc1, = accuracy(logits, y, topk=(1,))
        running_loss += loss.item() * x.size(0)
        running_acc += (acc1 / 100.0) * x.size(0)

    n = len(loader.dataset)
    return running_loss / n, running_acc / n


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Optional WandB
    if args.wandb:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args))

    # Load data
    train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    # Pretrained MobileNetV2
    model = mobilenetv2_cifar10(pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)

    best_acc = 0.0

    for epoch in range(args.epochs):
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_acc = evaluate(model, test_loader, device)

        if scheduler:
            scheduler.step()

        print(f"Epoch {epoch+1}/{args.epochs} | LR {lr:.4f} | "
              f"Train Loss {train_loss:.4f} | Train Acc {train_acc*100:.2f}% | Test Acc {test_acc:.2f}%")

        if args.wandb:
            wandb.log({
                "epoch": epoch + 1,
                "lr": lr,
                "train_loss": train_loss,
                "train_acc": train_acc * 100.0,
                "test_acc": test_acc,
            })

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "best_acc": best_acc,
                "args": vars(args),
            }, args.save_path)

    print(f"\nBest Test Accuracy: {best_acc:.2f}%")

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
