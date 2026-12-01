import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


class BuildError(Exception):
    pass


def _split_top_level(text):
    parts, depth, current = [], 0, ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return [p.strip() for p in parts]


def translate(source):
    out, position = "", 0
    pattern = re.compile(r"([A-Za-z_]\w*)\s*<<<")
    while True:
        match = pattern.search(source, position)
        if not match:
            out += source[position:]
            break
        end = source.find(">>>", match.end())
        if end < 0:
            raise BuildError("found '<<<' without a matching '>>>' in a kernel launch")
        config = _split_top_level(source[match.end():end])
        if len(config) < 2:
            raise BuildError(f"the launch of '{match.group(1)}' needs a grid size and a block size inside <<< >>>")
        out += source[position:match.start()]
        out += f"tt::launch({match.group(1)}, {config[0]}, {config[1]})"
        position = end + 3
    out = re.sub(r"^[ \t]*#[ \t]*include[ \t]*[<\"](cuda_runtime|cuda|device_launch_parameters)\.h[>\"]", "", out, flags=re.M)
    return out


def compiler():
    for name in (os.environ.get("CXX"), "c++", "clang++", "g++"):
        if name and shutil.which(name):
            return name
    raise BuildError("no C++ compiler found. Install clang or g++ (on Windows, use WSL) to check the CUDA puzzles.")


def build(source_path, build_dir):
    with open(source_path) as handle:
        source = handle.read()
    threaded = "__syncthreads" in source
    body = translate(source)
    header = '#include "cuda_cpu.h"\n#line 1 "kernel.cu"\n'
    if threaded:
        header = "#define TT_THREADED 1\n" + header
    with open(os.path.join(HERE, "cuda_cpu.h")) as handle:
        digest = hashlib.sha1((header + body + handle.read()).encode()).hexdigest()[:16]
    os.makedirs(build_dir, exist_ok=True)
    extension = "dylib" if sys.platform == "darwin" else "so"
    library = os.path.join(build_dir, f"{digest}.{extension}")
    if os.path.exists(library):
        return library
    translated = os.path.join(build_dir, f"{digest}.cpp")
    with open(translated, "w") as handle:
        handle.write(header + body)
    command = [compiler(), "-std=c++17", "-O1", "-w", "-shared", "-fPIC", "-pthread", "-I", HERE, translated, "-o", library]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        message = result.stderr.replace(translated, "kernel.cu").strip()
        raise BuildError("your kernel did not compile:\n" + "\n".join(message.splitlines()[:25]))
    return library
