"""Mutation operators. `allowed[i]` = VM indices task i may use (memory check)."""
import random
 
 
def random_reset(chrom, allowed, rate):
    """Each gene moves to a random FEASIBLE VM with probability `rate`."""
    return [random.choice(allowed[i]) if random.random() < rate else g
            for i, g in enumerate(chrom)]
 
 
def swap(chrom, allowed, rate):
    """With probability `rate`, swap the VMs of two tasks (only if both fit)."""
    c = chrom[:]
    if random.random() < rate:
        i, j = random.sample(range(len(c)), 2)
        if c[j] in allowed[i] and c[i] in allowed[j]:
            c[i], c[j] = c[j], c[i]
    return c
 
 
MUTATIONS = {"random_reset": random_reset, "swap": swap}
 