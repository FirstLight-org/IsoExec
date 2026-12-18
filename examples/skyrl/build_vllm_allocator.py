"""Build the vLLM 0.33.0 B200 sleep allocator into the specified private runtime."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import os
import subprocess
import sys
import sysconfig
import tempfile
from urllib.request import urlopen

REV = "4ba787ec9959e566d3b587a796dff07673324da5"
FILES = {"cumem_allocator.cpp": "20e9212af6e40c30fe78f2dc086cadf2650468aff85ab54a3ff7ac01aef84014",
         "cumem_allocator_compat.h": "bae7ae8ef7117b0ea1002c7bdb5863376971d0387648622fe5ffa39d5ac5c64f"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path ending in cumem_allocator.abi3.so")
    args = parser.parse_args()
    out = args.output.absolute()
    if importlib.metadata.version("vllm") != "0.33.0" or out.name != "cumem_allocator.abi3.so":
        parser.error("expected vLLM 0.33.0 and the cumem_allocator.abi3.so extension")
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        root = Path(folder)
        src = root / "csrc"
        src.mkdir()
        for name, expected in FILES.items():
            with urlopen(f"https://raw.githubusercontent.com/vllm-project/vllm/{REV}/csrc/{name}", timeout=60) as file:
                data = file.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"vLLM source digest mismatch for {name}")
            (src / name).write_bytes(data)
        patch = Path(__file__).with_name("vllm-0.33-cumem.patch").resolve()
        subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=root, check=True)
        so = root / out.name
        # The CUDA diagnostics use __FILE__. Keep the qualified source name in the binary
        # so building under a different node-local temporary path produces the same object.
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-fPIC", "-shared",
                        f"-fmacro-prefix-map={src}=fixed", "-I" + str(cuda / "include"), "-I" + sysconfig.get_path("include"),
                        str(src / "cumem_allocator.cpp"), "-L" + str(cuda / "lib64/stubs"), "-lcuda",
                        "-o", str(so)], check=True)
        subprocess.run([sys.executable, "-I", "-c", "import importlib.util,sys; "
                        "s=importlib.util.spec_from_file_location('cumem_allocator',sys.argv[1]); "
                        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m)", str(so)], check=True)
        so.replace(out)
    print(out)


if __name__ == "__main__":
    main()
