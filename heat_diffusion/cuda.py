"""Double-precision CUDA backend using the installed NVIDIA driver and bundled PTX."""

import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import sys


def check(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} failed with CUDA driver status {status}")


@lru_cache(maxsize=1)
def initialize():
    driver = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    check(driver.cuInit, 0)
    device = ct.c_int()
    check(driver.cuDeviceGet, ct.byref(device), 0)
    context, module, kernel = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    check(driver.cuDevicePrimaryCtxRetain, ct.byref(context), device)
    check(driver.cuCtxPushCurrent_v2, context)
    try:
        ptx = Path(__file__).with_name("step.ptx").read_bytes()
        log = ct.create_string_buffer(2048)
        options = (ct.c_int * 2)(5, 6)
        values = (ct.c_void_p * 2)(ct.addressof(log), len(log))
        status = driver.cuModuleLoadDataEx(ct.byref(module), ptx, 2, options, values)
        if status:
            raise RuntimeError(f"CUDA module error {status}: {log.value.decode(errors='replace')}")
        check(driver.cuModuleGetFunction, ct.byref(kernel), module, b"diffuse")
    finally:
        check(driver.cuCtxPopCurrent_v2, ct.byref(ct.c_void_p()))
    return driver, context, kernel


def advance(initial, source_rate, dt, steps, rx, ry, capture, frames):
    import numpy as np
    from .solver import SimulationResult, TemperatureFrame

    driver, context, kernel = initialize()
    field = np.array(initial, dtype=np.float64, order="C")
    heating = np.ascontiguousarray(source_rate, dtype=np.float64) * dt
    rows, cols = field.shape
    if field.size >= 2**32 or rows > 65535 * 8:
        raise ValueError("Grid exceeds CUDA kernel indexing limits.")
    size = ct.c_size_t(field.nbytes)
    with ExitStack() as resources:
        check(driver.cuCtxPushCurrent_v2, context)
        resources.callback(check, driver.cuCtxPopCurrent_v2, ct.byref(ct.c_void_p()))

        def upload(array):
            address = ct.c_uint64()
            check(driver.cuMemAlloc_v2, ct.byref(address), size)
            resources.callback(check, driver.cuMemFree_v2, address)
            check(driver.cuMemcpyHtoD_v2, address, ct.c_void_p(array.ctypes.data), size)
            return address

        first, second, heat = upload(field), upload(field), upload(heating)
        constants = [heat, ct.c_uint(cols), ct.c_uint(rows), ct.c_double(rx), ct.c_double(ry)]

        def arguments(src, dst):
            return (ct.c_void_p * 7)(*(ct.addressof(v) for v in (src, dst, *constants)))

        buffers = (first, second)
        params = (arguments(first, second), arguments(second, first))
        grid = ((cols - 2 + 31) // 32, (rows - 2 + 7) // 8)
        for step in range(1, steps + 1):
            check(driver.cuLaunchKernel, kernel, *grid, 1, 32, 8, 1, 0, None,
                  params[(step - 1) % 2], None)
            if step in capture or step == steps:
                check(driver.cuStreamSynchronize, None)
                check(driver.cuMemcpyDtoH_v2, ct.c_void_p(field.ctypes.data), buffers[step % 2], size)
                if step in capture:
                    frames.append(TemperatureFrame(step * dt, field.tolist()))
        return SimulationResult(field.tolist(), dt, steps, frames)
