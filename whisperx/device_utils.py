import torch


def get_default_device() -> str:
    """Prefer CUDA, then Ascend NPU, then CPU. MPS requires explicit selection."""
    if torch.cuda.is_available():
        return "cuda"
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return "npu"
    return "cpu"


def get_device_type(device):
    """Return the accelerator type of a torch.device or string device.

    Examples:
        >>> get_device_type("cuda:0")
        'cuda'
        >>> get_device_type("npu:0")
        'npu'
        >>> get_device_type("cpu")
        'cpu'
    """
    if isinstance(device, torch.device):
        return device.type
    if isinstance(device, str):
        return device.split(":")[0]
    return str(device)


def get_torch_device(device: str, device_index: int | list[int]) -> str:
    # CTranslate2 can use multiple devices. The PyTorch models use the first one.
    if device in ("cuda", "npu"):
        index = device_index[0] if isinstance(device_index, (list, tuple)) else device_index
        return f"{device}:{index}"
    return device
