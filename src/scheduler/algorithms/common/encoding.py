"""Convert between the team's Allocation dict and the GA/MA chromosome.

Chromosome: list[int]; gene i = index (in `vms`) of the VM running tasks[i].
Always keep `tasks` and `vms` in the same order when encoding/decoding.
"""
from scheduler.core.models import fits


def feasible_vms(tasks, vms):
    """allowed[i] = indices of the VMs that task i fits on (memory check)."""
    return [[j for j, v in enumerate(vms) if fits(t, v)] for t in tasks]


def decode(chrom, tasks, vms):
    return {t["id"]: vms[g]["id"] for t, g in zip(tasks, chrom)}


def encode(allocation, tasks, vms):
    idx = {v["id"]: j for j, v in enumerate(vms)}
    return [idx[allocation[t["id"]]] for t in tasks]
