"""The schedule of one GLM FP8 projection: K, N, the policy's segment length, the declared largest TP degree and the
hash of the declaration it was derived from (``deployment.projection_schedule``)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectionSchedule:
    k: int
    n: int
    segment_length: int
    max_tp: int
    manifest_hash: str

    def local_segments(self, n, k, tp_degree):
        if (type(tp_degree) is not int or tp_degree < 1 or self.max_tp % tp_degree
                or n != self.n or k * tp_degree != self.k):
            raise ValueError("local projection dimensions or TP degree disagree with the policy manifest")
        return k // self.segment_length
