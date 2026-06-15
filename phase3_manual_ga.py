# Copy the city setup from phase2 first
import numpy as np
import random

random.seed(42)
np.random.seed(42)

NUM_CITIES = 15
NUM_VEHICLES = 3
DEPOT = 0
GENERATIONS = 30
POP_SIZE = 100

cities = [(random.randint(0, 100), random.randint(0, 100)) for _ in range(NUM_CITIES)]

def euclidean(c1, c2):
    return np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)

dist_matrix = [[euclidean(cities[i], cities[j]) for j in range(NUM_CITIES)] for i in range(NUM_CITIES)]

# ── STEP 1: Individual = a shuffled list of city indices (not including depot)
# e.g. [3, 7, 1, 14, 6, 2, 11, 8, 5, 13, 4, 9, 10, 12]
# Vehicles split this list equally among themselves

def create_individual():
    route = list(range(1, NUM_CITIES))  # cities 1 to 14
    random.shuffle(route)
    return route

# ── STEP 2: Fitness = total distance all vehicles travel
def fitness(individual):
    total = 0
    chunk = len(individual) // NUM_VEHICLES

    for v in range(NUM_VEHICLES):
        start = v * chunk
        end = start + chunk if v < NUM_VEHICLES - 1 else len(individual)
        segment = [DEPOT] + individual[start:end] + [DEPOT]

        for i in range(len(segment) - 1):
            total += dist_matrix[segment[i]][segment[i+1]]

    return total  # lower = better

# ── STEP 3: Selection — pick the better of 3 random individuals (tournament)
def tournament_select(population, k=3):
    competitors = random.sample(population, k)
    return min(competitors, key=fitness)  # min because lower distance = better

# ── STEP 4: Crossover — Ordered Crossover (OX)
# Takes two parents, produces a child that preserves order from both
def ordered_crossover(p1, p2):
    size = len(p1)
    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size
    child[start:end] = p1[start:end]  # copy a slice from parent 1

    # Fill remaining positions from parent 2, preserving order
    remaining = [gene for gene in p2 if gene not in child]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = remaining[idx]
            idx += 1
    return child

# ── STEP 5: Mutation — swap two random cities
def mutate(individual, prob=0.1):
    if random.random() < prob:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual

# ── STEP 6: Run the GA loop
population = [create_individual() for _ in range(POP_SIZE)]

print(f"{'Gen':>4} | {'Best Distance':>14} | {'Avg Distance':>12}")
print("-" * 38)

best_fitness_per_gen = []

for gen in range(GENERATIONS):
    # Evaluate all
    scored = [(ind, fitness(ind)) for ind in population]
    scored.sort(key=lambda x: x[1])

    best = scored[0][1]
    avg = sum(s for _, s in scored) / len(scored)
    best_fitness_per_gen.append(best)

    print(f"{gen:>4} | {best:>14.2f} | {avg:>12.2f}")

    # Build next generation
    next_gen = [scored[0][0]]  # elitism: keep best

    while len(next_gen) < POP_SIZE:
        p1 = tournament_select(population)
        p2 = tournament_select(population)
        child = ordered_crossover(p1, p2)
        child = mutate(child)
        next_gen.append(child)

    population = next_gen

print(f"\nBest solution distance: {best_fitness_per_gen[-1]:.2f}")
print(f"Improvement: Gen 0 = {best_fitness_per_gen[0]:.2f}  →  Gen 29 = {best_fitness_per_gen[-1]:.2f}")