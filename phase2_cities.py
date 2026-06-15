import numpy as np
import random
import matplotlib.pyplot as plt

# Reproducible randomness
random.seed(42)
np.random.seed(42)

NUM_CITIES = 15   # 14 delivery points + 1 depot
DEPOT = 0         # Index 0 is always the depot

# Generate random (x, y) coordinates for each city
cities = [(random.randint(0, 100), random.randint(0, 100)) 
          for _ in range(NUM_CITIES)]

print("City coordinates:")
for i, city in enumerate(cities):
    label = "DEPOT" if i == 0 else f"City {i}"
    print(f"  {label}: {city}")

# Build distance matrix — dist_matrix[i][j] = distance between city i and j
def euclidean(c1, c2):
    return np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)

dist_matrix = [[euclidean(cities[i], cities[j]) 
                for j in range(NUM_CITIES)] 
               for i in range(NUM_CITIES)]

print(f"\nDistance from City 1 to City 2: {dist_matrix[1][2]:.2f}")
print(f"Distance from Depot to City 5: {dist_matrix[0][5]:.2f}")

# Visualize the cities
x_coords = [c[0] for c in cities]
y_coords = [c[1] for c in cities]

plt.figure(figsize=(8, 8))
plt.scatter(x_coords[1:], y_coords[1:], s=100, c='blue', label='Delivery Points')
plt.scatter(*cities[0], s=200, c='red', marker='*', label='Depot')

for i, (x, y) in enumerate(cities):
    plt.annotate(f"{'D' if i==0 else i}", (x+1, y+1), fontsize=9)

plt.title("VRP City Map")
plt.legend()
plt.grid(True)
plt.savefig("city_map.png")
plt.show()
print("\nCity map saved!")