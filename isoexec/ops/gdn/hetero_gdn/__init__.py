"""The heterogeneous op class's GatedDeltaNet operators: ONE portable source per operator (``kernels/``,
``SOURCES.json``), compiled for sm_90a and for sm_100a, with the code both sides share.

    kernels/core       the chunk-form gated delta rule (prefill, chunked prefill, decode, trainer forward),
                       owning the input l2 norm and the gates; recipe ``ops/gdn/hetero_recipe.py``
    kernels/conv       the width-4 causal short convolution and its decode update;
                       recipe ``ops/gdn/hetero_recipe_conv.py``
    kernels/reference  the primitives of the literal reference (``reference.py``)

The bindings are ``ops/gdn/gdn_sm90_100`` + ``ops/gdn/conv_sm90_100`` (Hopper) and ``ops/gdn/gdn_sm100_90`` +
``ops/gdn/conv_sm100_90`` (Blackwell). Importing this package builds nothing.
"""

from pathlib import Path

TREE = Path(__file__).resolve().parent
KERNELS = TREE / "kernels"
ORACLE = TREE / "oracle" / "h100_gdn_isoexec.json"
