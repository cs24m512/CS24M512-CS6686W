import torch
import torch.nn as nn

PRUNABLE_MODULES = (nn.Conv2d, nn.Linear)

def get_prunable_parameters(model):
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_MODULES):
            yield name, module, module.weight

def global_magnitude_pruning(model, prune_ratio: float):
    # collect all weights
    all_weights = []
    for _, _, W in get_prunable_parameters(model):
        all_weights.append(W.detach().abs().flatten())
    all_weights = torch.cat(all_weights)

    k = int(prune_ratio * all_weights.numel())
    if k == 0:
        threshold = 0.0
    else:
        threshold, _ = torch.kthvalue(all_weights, k)
    # apply masks
    total, remaining = 0, 0
    for name, module, W in get_prunable_parameters(model):
        mask = (W.detach().abs() > threshold).float()
        module.register_buffer("weight_mask", mask)
        with torch.no_grad():
            W.mul_(mask)
        total += mask.numel()
        remaining += mask.sum().item()

    sparsity = 1.0 - remaining / total
    print(f"Applied pruning: global threshold={threshold:.4f}, sparsity={sparsity:.4f}")
    return sparsity

def apply_pruning_masks(model):
    # call this before each forward if you fine-tune after pruning
    for module in model.modules():
        if hasattr(module, "weight_mask"):
            with torch.no_grad():
                module.weight.mul_(module.weight_mask)
