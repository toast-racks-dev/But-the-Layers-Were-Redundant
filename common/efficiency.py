"""Measure tensor storage and synchronize CUDA devices for timing."""


def memory_by_device(model):
    """Return bytes per device, counting shared parameter and buffer storage once."""
    result, seen = {}, set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.device.type == "meta":
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            result[str(tensor.device)] = (
                result.get(str(tensor.device), 0) + storage.nbytes()
            )
    return result


def synchronize():
    import torch

    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
