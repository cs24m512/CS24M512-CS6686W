# MobileNet-v2 CIFAR-10 Compression — Pruning + Quantization

This repository implements a **configurable model compression pipeline** for **MobileNet-v2** trained on **CIFAR-10**, as part of the *System Engineering for Deep Learning* assignment.

The project includes:

- Fine-tuning MobileNet-v2 using ImageNet-pretrained weights  
- Configurable **global magnitude pruning**  
- Configurable **uniform symmetric quantization** for **weights** and **activations**  
- Evaluation of model size, sparsity, activation memory, and accuracy  
- WandB integration for sweeps and visualization (parallel-coordinates plot)

All results below reflect the actual runs reported.

---

## Repository Structure

```
.
├── train.py                   # Fine-tune MobileNet-v2 on CIFAR-10
├── eval.py                    # Evaluate baseline or compressed model
├── compress.py                # Apply pruning + quantization; log compression stats
│
├── models/
│   └── mobilenetv2_cifar.py   # MobileNet-v2 adapted for 32×32 CIFAR-10
│
├── compression/
│   ├── pruning.py             # Global unstructured magnitude pruning
│   └── quantization.py        # Weight + activation quantization wrapper
│
├── utils/
│   ├── data.py                # CIFAR-10 dataloaders with augmentation
│   ├── metrics.py             # Accuracy utilities
│   ├── seed.py                # Global seed setup for reproducibility
│   └── activations.py         # Forward hook utility to estimate activation size
│
└── checkpoints/               # Stores baseline + compressed model weights
```

---

# Environment Setup

### 1. Create Python environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.\.venv\Scriptsctivate         # Windows PowerShell
```

### 2. Install dependencies

```bash
pip install torch torchvision wandb matplotlib pandas
```

Optional:

```bash
wandb login
```

---

# Reproducibility

We fix all random seeds using:

```python
from utils.seed import set_seed
set_seed(42)
```

This seeds:

- Python `random`
- NumPy
- PyTorch CPU/GPU kernels
- cuDNN deterministic flags

---

## 1. Fine-Tune MobileNet-v2 (Baseline)

```bash
python train.py   --data_dir ./data   --save_path ./checkpoints/mobilenetv2_finetuned.pth   --epochs 30   --batch_size 128   --optimizer sgd   --lr 0.01   --momentum 0.9   --weight_decay 5e-4   --nesterov   --lr_scheduler cosine   --label_smoothing 0.1   --pretrained   --seed 42
```

### Expected Result:
**≈93% accuracy**

---

## 2. Evaluate Baseline Model

```bash
python eval.py   --data_dir ./data   --checkpoint ./checkpoints/mobilenetv2_finetuned.pth   --batch_size 256   --seed 42
```

---

## 3. Compress the Model (Pruning + Quantization)

Example command:

```bash
python compress.py   --data_dir ./data   --checkpoint ./checkpoints/mobilenetv2_finetuned.pth   --save_path ./checkpoints/compressed_p0.3_w8_a8.pth   --prune_ratio 0.3   --weight_bits 8   --act_bits 8   --batch_size 256   --seed 42   --wandb
```

---

## 4. Summary of Compression Results (From Actual WandB Runs)

| Prune | Weight Bits | Act Bits | Weight CR | Act CR | Accuracy (%) |
|-------|--------------|----------|-----------|--------|--------------|
| 0.2 | 8 | 8 | **3.6×** | 4× | **91.78** |
| 0.3 | 8 | 8 | **3.6×** | 4× | **91.51** |
| 0.5 | 8 | 8 | **3.6×** | 4× | 89.26 |
| 0.7 | 8 | 8 | **3.6×** | 4× | 11.30 |
| 0.3 | 4 | 8 | **6.4×** | 4× | 39.41 |
| 0.5 | 4 | 8 | **6.4×** | 4× | 36.59 |
| 0.3 | 8 | 4 | **3.6×** | 8× | 10.52 |

### Best trade-off:
`prune_ratio = 0.3`, `weight_bits = 8`, `act_bits = 8`  
→ **91.5% accuracy**, **3.6× model compression**, final size ≈ **2.36 MB**

---

## 5. Run All Experiments (8 Required)

```bash
# Mild pruning + 8-bit
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.2 --weight_bits 8 --act_bits 8 --wandb
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.3 --weight_bits 8 --act_bits 8 --wandb
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.5 --weight_bits 8 --act_bits 8 --wandb
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.7 --weight_bits 8 --act_bits 8 --wandb

# 4-bit weights
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.3 --weight_bits 4 --act_bits 8 --wandb
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.5 --weight_bits 4 --act_bits 8 --wandb

# 4-bit activations
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.3 --weight_bits 8 --act_bits 4 --wandb
python compress.py --checkpoint checkpoints/mobilenetv2_finetuned.pth --prune_ratio 0.5 --weight_bits 8 --act_bits 4 --wandb
```

---

## 6. WandB Visualization

Project URL:

```
https://wandb.ai/cs24m512-iit-madras/cs6686_mobilenet_cifar10
```

To generate the **Parallel Coordinates Plot**:

1. Select all compression runs  
2. Add chart → *Parallel Coordinates*  
3. Choose axes:
   - prune_ratio  
   - weight_bits  
   - act_bits  
   - weight_cr  
   - test_acc  
4. Download PNG for your report  


---

# 🎯 Summary

- Achieved **3.6× compression** with **minimal accuracy loss**  
- Demonstrated trade-offs between pruning, weight bit-width, and activation bit-width  
- Produced required **8 experimental runs**  
- Fully reproducible using provided commands and fixed seed  

