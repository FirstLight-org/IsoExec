"""Serve a checkpoint with SGLang, through the native model or SGLang's own model class.

``python -m isoexec.runtimes.sglang.serve --model-path DIR --package isoexec.models.qwen3_5 [--native]
[--radix-cache] [--chunked-prefill-size N] [--overlap] [-- <extra sglang.launch_server args>]``. Both
arms take the same server arguments (page size, request bound, radix cache, chunked prefill, overlap
scheduling, decode CUDA graphs), so a throughput comparison differs only in the model implementation.
``--native`` is SGLang's built-in model.

SGLang is launched in this process, as ``python -m sglang.launch_server`` does, so the native model
can register with SGLang's argument resolution first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def launch_args(model_path: str, package: str, *, native: bool, tp: int, pp: int, max_running_requests: int,
                context_length: int, radix_cache: bool = False, chunked_prefill_size: int = -1,
                overlap: bool = False) -> tuple[list[str], dict[str, str]]:
    """``sglang.launch_server`` arguments and environment for one arm."""
    from .registration import engine_environment, server_settings

    raw = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    settings = server_settings({"package": package}, raw, max_running_requests=max_running_requests,
                               capture_max_tokens=2 * context_length, radix_cache=radix_cache,
                               chunked_prefill_size=chunked_prefill_size, overlap=overlap)
    env = {}
    if native:
        settings.pop("json_model_override_args")
    else:
        env = engine_environment(model_path)
    args = ["--model-path", model_path, "--tp-size", str(tp), "--pp-size", str(pp),
            "--context-length", str(context_length), "--trust-remote-code"]
    for name, value in settings.items():
        if isinstance(value, bool):
            args += [f"--{name.replace('_', '-')}"] if value else []
        else:
            args += [f"--{name.replace('_', '-')}", str(value)]
    return args, env


def has_gdn_layers(model_path: str, package: str) -> bool:
    """Whether the author model of this checkpoint has GDN layers (SGLang then keeps mamba state for it)."""
    import isoexec.nn
    from isoexec.compiler.source import ModelSource

    raw = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    return any(isinstance(module, isoexec.nn.GDN) for module in ModelSource(package=package).build_meta(raw).modules())


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--package", required=True, help="IsoExec author package, e.g. isoexec.models.qwen3_5")
    parser.add_argument("--native", action="store_true", help="serve SGLang's own model class instead")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--radix-cache", action="store_true",
                        help="SGLang's radix cache with the extra_buffer mamba strategy")
    parser.add_argument("--chunked-prefill-size", type=int, default=-1, help="-1 keeps chunked prefill off")
    parser.add_argument("--overlap", action="store_true", help="SGLang's overlapped scheduler")
    ns = parser.parse_args(own)
    args, env = launch_args(ns.model_path, ns.package, native=ns.native, tp=ns.tp, pp=ns.pp,
                            max_running_requests=ns.max_running_requests, context_length=ns.context_length,
                            radix_cache=ns.radix_cache, chunked_prefill_size=ns.chunked_prefill_size,
                            overlap=ns.overlap)
    os.environ.update(env)  # before SGLang imports: its model registry reads SGLANG_EXTERNAL_MODEL_PACKAGE
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    if not ns.native and ns.radix_cache and has_gdn_layers(ns.model_path, ns.package):
        from .registration import register_linear_attn_spec

        register_linear_attn_spec()
    server_args = prepare_server_args([*args, *extra])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
