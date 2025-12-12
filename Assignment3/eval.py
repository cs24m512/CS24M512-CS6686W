import argparse
import torch
from models.mobilenetv2_cifar import mobilenetv2_cifar10
from utils.data import get_cifar10_loaders
from utils.seed import set_seed
from compression.quantization import quantize_model_weights

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--compressed", action="store_true",
                        help="set if checkpoint is compressed (pruning+quantization already applied)")
    parser.add_argument("--weight_bits", type=int, default=8)
    parser.add_argument("--act_bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size)

    model = mobilenetv2_cifar10()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    if not args.compressed:
        # evaluate FP32 baseline
        pass
    else:
        # apply quantization wrappers using args.weight_bits/act_bits
        quantize_model_weights(model, args.weight_bits, args.act_bits)

    acc = evaluate(model, test_loader, device)
    print(f"Test Top-1 Accuracy: {acc:.2f}%")

def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            _, pred = outputs.max(1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total

if __name__ == "__main__":
    main()
