import torch
import torch.nn as nn
import torch.nn.functional as F

PRUNABLE_MODULES = (nn.Conv2d, nn.Linear)


def quantize_tensor(x: torch.Tensor, num_bits: int):
    if num_bits == 32:
        return x, None  # no quantization
    qmin = -2 ** (num_bits - 1)
    qmax = 2 ** (num_bits - 1) - 1

    max_val = x.abs().max()
    if max_val == 0:
        scale = torch.tensor(1.0, device=x.device, dtype=torch.float32)
    else:
        scale = max_val / qmax

    q = torch.round(x / scale).clamp(qmin, qmax).to(torch.int32)
    return q, scale


def dequantize_tensor(q: torch.Tensor, scale: torch.Tensor | None):
    if scale is None:
        return q
    return q.float() * scale


class QuantizedConvLinearWrapper(nn.Module):
    """
    Wraps Conv2d/Linear for weight quantization and activation fake-quantization.
    """

    def __init__(self, module: nn.Module, weight_bits: int, act_bits: int):
        super().__init__()
        assert isinstance(module, (nn.Conv2d, nn.Linear))
        self.weight_bits = weight_bits
        self.act_bits = act_bits

        self.is_conv = isinstance(module, nn.Conv2d)

        # Create a fresh module with same config, same device as original
        device = module.weight.device
        if self.is_conv:
            self.module = nn.Conv2d(
                module.in_channels,
                module.out_channels,
                module.kernel_size,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
                bias=module.bias is not None,
                padding_mode=module.padding_mode,
            ).to(device)
        else:
            self.module = nn.Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
            ).to(device)

        # copy weights/bias
        self.module.weight.data.copy_(module.weight.data)
        if module.bias is not None:
            self.module.bias.data.copy_(module.bias.data)

        # quantized weights & scale stored as buffers
        self.register_buffer("qweight", None)
        self.register_buffer("w_scale", None)

    def quantize_weights(self):
        # quantize current floating weights
        q, scale = quantize_tensor(self.module.weight.data, self.weight_bits)
        self.qweight = q
        self.w_scale = scale

    def forward(self, x):
        # fake-quantize activations
        if self.act_bits < 32:
            q_act, s_act = quantize_tensor(x, self.act_bits)
            x = dequantize_tensor(q_act, s_act)

        # dequantize weights if needed
        if self.weight_bits < 32 and self.qweight is not None:
            w = dequantize_tensor(self.qweight, self.w_scale)
        else:
            w = self.module.weight

        # ensure weights and bias are on same device as input
        w = w.to(x.device)
        bias = self.module.bias
        if bias is not None:
            bias = bias.to(x.device)

        if self.is_conv:
            return F.conv2d(
                x,
                w,
                bias,
                self.module.stride,
                self.module.padding,
                self.module.dilation,
                self.module.groups,
            )
        else:
            return F.linear(x, w, bias)


def quantize_model_weights(model: nn.Module, weight_bits: int, act_bits: int):
    """
    Replace Conv2d/Linear modules by wrappers for quantization.
    """
    for name, module in list(model.named_children()):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            wrapper = QuantizedConvLinearWrapper(module, weight_bits, act_bits)
            setattr(model, name, wrapper)
        else:
            quantize_model_weights(module, weight_bits, act_bits)

    # After wrapping, actually quantize the stored weights
    for m in model.modules():
        if isinstance(m, QuantizedConvLinearWrapper):
            m.quantize_weights()
