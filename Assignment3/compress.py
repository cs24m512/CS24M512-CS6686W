import argparse
import os
import torch
import wandb  # remove if you don't want wandb

from models.mobilenetv2_cifar import mobilenetv2_cifar10
from utils.data import get_cifar10_loaders
from utils.seed import set_seed
from compression.pruning import global_magnitude_pruning
from compression.quantization import quantize_model_weights, QuantizedConvLinearWrapper
from utils.activations import ActivationCounter


def parse_args():
    parser = argparse.ArgumentParser(description="Prune + Quantize MobileNetV2 on CIFAR-10")

    # Data / IO
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to baseline/fine-tuned checkpoint (.pth)")
    parser.add_argument("--save_path", type=str, default="./checkpoints/compressed.pth")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # Compression hyperparams
    parser.add_argument("--prune_ratio", type=float, default=0.5,
                        help="Fraction of weights to prune globally (0.0–0.9)")
    parser.add_argument("--weight_bits", type=int, default=8,
                        help="Quantization bits for weights (e.g., 8, 4)")
    parser.add_argument("--act_bits", type=int, default=8,
                        help="Quantization bits for activations (e.g., 8, 4)")

    # WandB
    parser.add_argument("--wandb", action="store_true",
                        help="Enable logging to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="cs6686_mobilenet_cifar10")
    parser.add_argument("--wandb_entity", type=str, default="cs24m512-iit-madras")

    return parser.parse_args()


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


def count_dense_weight_bytes(model, bits=32):
    """Dense FP32 reference size for all Conv/Linear weights."""
    total_elems = 0
    for m in model.modules():
        if hasattr(m, "weight") and isinstance(m.weight, torch.nn.Parameter):
            total_elems += m.weight.numel()
    return total_elems * bits / 8.0


def compute_compressed_weight_bytes(model, weight_bits):
    """
    Approximate compressed storage:
    - Non-zero weights stored in 'weight_bits'
    - Binary masks (1 bit per weight)
    - One FP32 scale per quantized module
    """
    weight_elems_nonzero = 0
    weight_elems_total = 0
    num_scales = 0

    for m in model.modules():
        if hasattr(m, "weight") and isinstance(m.weight, torch.nn.Parameter):
            W = m.weight.detach()
            weight_elems_total += W.numel()

            if hasattr(m, "weight_mask"):
                weight_elems_nonzero += (W != 0).sum().item()
            else:
                weight_elems_nonzero += W.numel()

            num_scales += 1

    weights_bytes = weight_elems_nonzero * weight_bits / 8.0
    mask_bytes = weight_elems_total * 1.0 / 8.0
    scale_bytes = num_scales * 4.0

    return weights_bytes + mask_bytes + scale_bytes


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # ✅ FORCE CPU to avoid device mismatch headaches
    device = torch.device("cpu")
    print(f"Using device: {device} (CPU-only for compression)")

    # Optional WandB init
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config={
                "prune_ratio": args.prune_ratio,
                "weight_bits": args.weight_bits,
                "act_bits": args.act_bits,
                "checkpoint": args.checkpoint,
            },
        )

    # Data (test loader only)
    _, test_loader = get_cifar10_loaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )

    # Load baseline / fine-tuned model on CPU
    model = mobilenetv2_cifar10(pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    # --- Dense reference sizes ---
    dense_weight_bytes = count_dense_weight_bytes(model, bits=32)

    # --- 1) Pruning ---
    print(f"\n==> Pruning with prune_ratio={args.prune_ratio}")
    sparsity = global_magnitude_pruning(model, args.prune_ratio)
    print(f"Sparsity after pruning: {sparsity:.4f}")

    # --- 2) Quantization wrapping ---
    print(f"==> Quantizing weights (bits={args.weight_bits}) and activations (bits={args.act_bits})")
    quantize_model_weights(model, args.weight_bits, args.act_bits)

    # model is already on CPU; no need to move again

    # --- 3) Compressed weight storage estimate ---
    compressed_weight_bytes = compute_compressed_weight_bytes(model, args.weight_bits)
    weight_cr = dense_weight_bytes / compressed_weight_bytes

    print(f"\nDense weights: {dense_weight_bytes/1e6:.3f} MB")
    print(f"Compressed weights: {compressed_weight_bytes/1e6:.3f} MB")
    print(f"Weight Compression Ratio (CR_weights): {weight_cr:.2f}x")

    # --- 4) Activation size estimate with ActivationCounter ---
    act_counter = ActivationCounter()
    for m in model.modules():
        if isinstance(m, QuantizedConvLinearWrapper):
            act_counter.add_module(m)

    model.eval()
    dense_act_bytes = 0.0
    compressed_act_bytes = 0.0

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            act_counter.clear()
            _ = model(x)
            dense_act_bytes = act_counter.bytes_dense(dtype_bits=32)
            compressed_act_bytes = act_counter.bytes_quantized(bits=args.act_bits)
            break  # only first batch for estimate

    act_cr = dense_act_bytes / compressed_act_bytes if compressed_act_bytes > 0 else 1.0

    print(f"\nDense activations per batch (estimate): {dense_act_bytes/1e6:.3f} MB")
    print(f"Compressed activations per batch (estimate): {compressed_act_bytes/1e6:.3f} MB")
    print(f"Activation Compression Ratio (CR_acts): {act_cr:.2f}x")

    # --- 5) Evaluate accuracy of compressed model ---
    print("\n==> Evaluating compressed model...")
    test_acc = evaluate(model, test_loader, device)
    print(f"Compressed model Test Accuracy: {test_acc:.2f}%")

    # --- 6) Save compressed model + metadata ---
    torch.save(
        {
            "model_state": model.state_dict(),
            "prune_ratio": args.prune_ratio,
            "weight_bits": args.weight_bits,
            "act_bits": args.act_bits,
            "sparsity": sparsity,
            "dense_weight_bytes": dense_weight_bytes,
            "compressed_weight_bytes": compressed_weight_bytes,
            "weight_cr": weight_cr,
            "dense_act_bytes": dense_act_bytes,
            "compressed_act_bytes": compressed_act_bytes,
            "act_cr": act_cr,
            "test_acc": test_acc,
        },
        args.save_path,
    )
    print(f"\nSaved compressed model to: {args.save_path}")

    if args.wandb:
        wandb.log({
            "sparsity": sparsity,
            "weight_cr": weight_cr,
            "act_cr": act_cr,
            "dense_weight_mb": dense_weight_bytes / (1024 ** 2),
            "compressed_weight_mb": compressed_weight_bytes / (1024 ** 2),
            "dense_act_mb": dense_act_bytes / (1024 ** 2),
            "compressed_act_mb": compressed_act_bytes / (1024 ** 2),
            "test_acc": test_acc,
        })
        wandb.finish()


if __name__ == "__main__":
    main()
