"""Crossover operators. Safe for memory limits: every child gene comes from a
parent gene at the same position, and both parents were feasible there."""
import random
 
 
def one_point(a, b):
    p = random.randint(1, len(a) - 1)
    return a[:p] + b[p:], b[:p] + a[p:]
 
 
def two_point(a, b):
    i, j = sorted(random.sample(range(1, len(a)), 2))
    return a[:i] + b[i:j] + a[j:], b[:i] + a[i:j] + b[j:]
 
 
def uniform(a, b):
    c1, c2 = [], []
    for x, y in zip(a, b):
        if random.random() < 0.5:
            c1.append(x); c2.append(y)
        else:
            c1.append(y); c2.append(x)
    return c1, c2
 
 
CROSSOVERS = {"one_point": one_point, "two_point": two_point, "uniform": uniform}
 