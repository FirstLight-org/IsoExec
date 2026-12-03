"""The Hopper side of the heterogeneous class's log-softmax (``sm90_100``; twin: ``logprobs_sm100_90``).

Recipe: ``ops/logprobs/hetero_recipe.py`` (online leaf recipe v1, 256 lanes, one segment per vocabulary
shard); kernels: ``logprobs_sm90/csrc`` built for sm90 (``ops/logprobs/hetero_logprobs``). Importing this
package builds nothing. No ``sampler`` module: the engine draws tokens by the class's draw recipe
(``ops/logprobs/hetero_recipe_draw.py``: the vocab-parallel head in ``shard``, vLLM's gathered ``gumbel_sample`` at
the recipe's pins, or the draw kernel with temperature / top-k / top-p, ``shard.topkp_draw``) and scores them with
this recipe on both devices."""

from isoexec.ops.logprobs.logprobs_sm90_100.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
