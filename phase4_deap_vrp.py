import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# ── Setup ───────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

NUM_CITIES   = 15
NUM_VEHICLES = 3
DEPOT        = 0
POP_SIZE     = 100
GENERATIONS  = 30
CX_PROB      = 0.7
MUT_PROB     = 0.2

cities = [(random.randint(0, 100), random.randint(0, 100))
          for _ in range(NUM_CITIES)]

dist_matrix = [[np.sqrt((cities[i][0]-cities[j][0])**2 +
                        (cities[i][1]-cities[j][1])**2)
                for j in range(NUM_CITIES)]
               for i in range(NUM_CITIES)]

# ── DEAP: Define Fitness & Individual ──────────────────────────────
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

# ── Fitness Function ────────────────────────────────────────────────
def eval_vrp(individual):
    total = 0
    chunk = len(individual) // NUM_VEHICLES

    for v in range(NUM_VEHICLES):
        start   = v * chunk
        end     = start + chunk if v < NUM_VEHICLES - 1 else len(individual)
        segment = [DEPOT] + individual[start:end] + [DEPOT]

        for i in range(len(segment) - 1):
            total += dist_matrix[segment[i]][segment[i+1]]

    return (total,)

# ── Toolbox ─────────────────────────────────────────────────────────
toolbox = base.Toolbox()

cities_to_visit = list(range(1, NUM_CITIES))

toolbox.register("indices",    random.sample, cities_to_visit, len(cities_to_visit))
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", eval_vrp)

# ── FIX: ox_crossover wrapper (cxOrdered needs 0-based values) ─────
def ox_crossover(ind1, ind2):
    shifted1 = [x - 1 for x in ind1]
    shifted2 = [x - 1 for x in ind2]
    tools.cxOrdered(shifted1, shifted2)
    ind1[:] = [x + 1 for x in shifted1]
    ind2[:] = [x + 1 for x in shifted2]
    return ind1, ind2

toolbox.register("mate",   ox_crossover)
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# ── Run GA ──────────────────────────────────────────────────────────
def run_ga():
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    print("Running DEAP Genetic Algorithm...")
    print(f"{'Gen':>4} | {'Min Distance':>13} | {'Avg Distance':>13}")
    print("-" * 40)

    pop, log = algorithms.eaSimple(
        pop, toolbox,
        cxpb=CX_PROB,
        mutpb=MUT_PROB,
        ngen=GENERATIONS,
        stats=stats,
        halloffame=hof,
        verbose=False
    )

    for record in log:
        print(f"{record['gen']:>4} | {record['min']:>13.2f} | {record['avg']:>13.2f}")

    return pop, log, hof

pop, log, hof = run_ga()

# ── Results ─────────────────────────────────────────────────────────
best_individual = hof[0]
best_distance   = eval_vrp(best_individual)[0]
first_gen_min   = log[0]['min']
last_gen_min    = log[-1]['min']
improvement_pct = ((first_gen_min - last_gen_min) / first_gen_min) * 100

print(f"\n{'='*40}")
print(f"  Best Distance Found : {best_distance:.2f}")
print(f"  Gen 0  (start)      : {first_gen_min:.2f}")
print(f"  Gen 29 (end)        : {last_gen_min:.2f}")
print(f"  Improvement         : {improvement_pct:.1f}%")
print(f"{'='*40}")
print(f"\nBest Route Order: {best_individual}")
# ==========================================
# VISUALIZATION SECTION
# ==========================================

# ----- Convergence Graph -----
plt.close('all')

gen = log.select("gen")
min_fit = log.select("min")
avg_fit = log.select("avg")

plt.figure(figsize=(10, 5))

plt.plot(
    gen,
    min_fit,
    marker='o',
    linewidth=2,
    label="Minimum Distance"
)

plt.plot(
    gen,
    avg_fit,
    marker='x',
    linewidth=2,
    label="Average Distance"
)

plt.xlabel("Generation")
plt.ylabel("Distance")
plt.title("GA Convergence for Vehicle Routing Problem")
plt.legend()
plt.grid(True)

plt.annotate(
    f"Best = {min_fit[-1]:.2f}",
    xy=(gen[-1], min_fit[-1]),
    xytext=(gen[-1]-5, min_fit[-1]+30),
    arrowprops=dict(arrowstyle="->")
)

plt.savefig("convergence_graph.png")
plt.show()


# ----- Route Visualization -----
plt.close('all')

colors = ['blue', 'orange', 'green']

plt.figure(figsize=(8, 8))

# Plot Depot and Cities
for i, city in enumerate(cities):
    if i == 0:
        plt.scatter(
            city[0],
            city[1],
            s=250,
            c='black',
            marker='*',
            zorder=5
        )

        plt.annotate(
            "Depot",
            (city[0] + 1, city[1] + 1),
            fontsize=12,
            fontweight='bold'
        )
    else:
        plt.scatter(
            city[0],
            city[1],
            s=100,
            c='skyblue',
            zorder=4
        )

        plt.annotate(
            str(i),
            (city[0] + 1, city[1] + 1),
            fontsize=9
        )

chunk = len(best_individual) // NUM_VEHICLES

# Draw routes
for v in range(NUM_VEHICLES):
    start = v * chunk
    end = start + chunk if v < NUM_VEHICLES - 1 else len(best_individual)

    route = [DEPOT] + best_individual[start:end] + [DEPOT]

    x = [cities[i][0] for i in route]
    y = [cities[i][1] for i in route]

    plt.plot(
        x,
        y,
        color=colors[v],
        linewidth=2,
        marker='o',
        markersize=6,
        label=f"Vehicle {v+1}"
    )

plt.title("Optimized Vehicle Routes")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.legend()
plt.grid(True)

plt.savefig("best_route.png")
plt.show()