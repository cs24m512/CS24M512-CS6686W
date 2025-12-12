import torch

class ActivationCounter:
    def __init__(self):
        self.handles = []
        self.total_elements = 0

    def add_module(self, module):
        handle = module.register_forward_hook(self.hook_fn)
        self.handles.append(handle)

    def hook_fn(self, module, inp, out):
        if isinstance(out, (tuple, list)):
            for o in out:
                self.total_elements += o.numel()
        else:
            self.total_elements += out.numel()

    def clear(self):
        self.total_elements = 0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def bytes_dense(self, dtype_bits=32):
        return self.total_elements * dtype_bits / 8.0

    def bytes_quantized(self, bits):
        return self.total_elements * bits / 8.0
