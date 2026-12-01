import ctypes
import importlib.util
import json
import os
import sys
import traceback

import numpy as np

from . import Case, Out

SENTINEL = -1234.5
CANARY = 7.25e33
GUARD = 4096


def load_tests(folder):
    spec = importlib.util.spec_from_file_location("puzzle_tests", os.path.join(folder, "tests.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing_requirement(tests, source):
    with open(source) as handle:
        text = handle.read()
    for options, message in getattr(tests, "REQUIRES", []):
        if not any(option in text for option in options):
            return message
    return None


def compare(got, expected, case):
    got = np.asarray(got).reshape(expected.shape)
    if np.issubdtype(expected.dtype, np.floating):
        unwritten = (got == SENTINEL) & (expected != SENTINEL)
        if unwritten.any():
            index = tuple(int(i) for i in np.argwhere(unwritten)[0])
            return f"index {_show(index)} was never written ({int(unwritten.sum())} of {expected.size} elements untouched)"
        wrong = ~np.isclose(got, expected, atol=case.atol, rtol=case.rtol, equal_nan=True)
    else:
        wrong = got != expected
    if not wrong.any():
        return None
    index = tuple(int(i) for i in np.argwhere(wrong)[0])
    return (
        f"first wrong index {_show(index)}: got {_number(got[index])}, expected {_number(expected[index])}"
        f" ({int(wrong.sum())} of {expected.size} wrong)"
    )


def _show(index):
    return str(index[0]) if len(index) == 1 else str(list(index))


def _number(value):
    return f"{float(value):.6g}" if np.issubdtype(np.asarray(value).dtype, np.floating) else str(int(value))


def _user_line(error, path):
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if os.path.abspath(frame.filename) == os.path.abspath(path):
            return f" (kernel.py line {frame.lineno})"
    return ""


def run_triton(folder, source):
    from .triton_cpu import install, language

    install()
    import torch

    spec = importlib.util.spec_from_file_location("puzzle_kernel", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "solve"):
        raise RuntimeError("kernel.py must define a function called solve")
    tests = load_tests(folder)
    required = missing_requirement(tests, source)
    results = []
    for case in tests.cases():
        args, outputs = [], []
        for value in case.args:
            if isinstance(value, Out):
                tensor = torch.full(value.shape, SENTINEL if value.dtype.kind == "f" else -1, dtype=getattr(torch, value.dtype.name))
                outputs.append(tensor)
                args.append(tensor)
            elif isinstance(value, np.ndarray):
                args.append(torch.from_numpy(value.copy()))
            else:
                args.append(value)
        language.STATE.programs = 0
        message = None
        try:
            module.solve(*args)
            for tensor, expected in zip(outputs, case.expected):
                message = message or compare(tensor.numpy(), expected, case)
        except language.KernelError as error:
            message = str(error)
        except NotImplementedError:
            message = "not implemented yet"
        except Exception as error:
            message = f"{type(error).__name__}: {error}{_user_line(error, source)}"
        message = message or required
        results.append({"name": case.name, "passed": message is None, "message": message, "info": f"{language.STATE.programs} programs"})
    return results


def _guarded(shape, dtype, fill):
    size = int(np.prod(shape)) if len(shape) else 1
    block = np.full(size + 2 * GUARD, CANARY if dtype.kind == "f" else 0x5A5A5A5A, dtype=dtype)
    block[GUARD:GUARD + size] = fill
    return block, size


def run_cuda(folder, source, build_dir):
    from .cuda_cpu.build import build

    library = ctypes.CDLL(build(source, build_dir))
    if not hasattr(library, "solve"):
        raise RuntimeError('kernel.cu must define extern "C" void solve(...)')
    library.solve.restype = None
    library.tt_last_error.restype = ctypes.c_char_p
    library.tt_threads.restype = ctypes.c_long
    library.tt_launches.restype = ctypes.c_long
    tests = load_tests(folder)
    required = missing_requirement(tests, source)
    results = []
    for case in tests.cases():
        args, outputs, inputs = [], [], []
        for value in case.args:
            if isinstance(value, Out):
                block, size = _guarded(value.shape, value.dtype, SENTINEL if value.dtype.kind == "f" else -1)
                outputs.append((block, size, value))
                args.append(ctypes.c_void_p(block.ctypes.data + GUARD * block.itemsize))
            elif isinstance(value, np.ndarray):
                block, size = _guarded(value.shape, value.dtype, value.reshape(-1))
                inputs.append((block, block.copy()))
                args.append(ctypes.c_void_p(block.ctypes.data + GUARD * block.itemsize))
            elif isinstance(value, float):
                args.append(ctypes.c_float(value))
            else:
                args.append(ctypes.c_int(int(value)))
        library.tt_reset()
        library.solve(*args)
        message = library.tt_last_error().decode() or None
        for block, original in inputs:
            if message is None and not np.array_equal(block, original, equal_nan=True):
                message = "an input array was modified (or you wrote past the end of a buffer)"
        for (block, size, spec), expected in zip(outputs, case.expected):
            if message:
                break
            edges = np.concatenate([block[:GUARD], block[GUARD + size:]])
            if not np.all(edges == edges[0]):
                message = "wrote outside the output buffer. Check the bounds test, for example if (i < n)."
            else:
                message = compare(block[GUARD:GUARD + size].reshape(spec.shape), expected, case)
        if message is None and library.tt_launches() == 0:
            message = "no kernel was launched. solve must launch your kernel with kernel<<<grid, block>>>(...)."
        message = message or required
        results.append({"name": case.name, "passed": message is None, "message": message, "info": f"{library.tt_threads()} threads"})
    return results


def main():
    kind, folder, source, build_dir = sys.argv[1:5]
    try:
        cases = run_triton(folder, source) if kind == "triton" else run_cuda(folder, source, build_dir)
        payload = {"status": "ok", "cases": cases}
    except Exception as error:
        payload = {"status": "error", "message": str(error) or type(error).__name__}
    print("\n@@RESULT@@" + json.dumps(payload))


if __name__ == "__main__":
    main()
