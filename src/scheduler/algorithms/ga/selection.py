"""Parent selection operators."""
import random
 
 
def tournament(population, fitnesses, k=3):
    """Pick k random individuals, return the best (lowest fitness)."""
    contenders = random.sample(range(len(population)), k)
    return population[min(contenders, key=lambda i: fitnesses[i])]
 
 
def roulette(population, fitnesses):
    """Fitness-proportionate selection for a minimisation problem."""
    worst = max(fitnesses)
    weights = [worst - f + 1e-9 for f in fitnesses]
    return random.choices(population, weights=weights, k=1)[0]
 