HEAD
# Vehicle Routing Problem using Genetic Algorithms

## Overview

This project solves the Vehicle Routing Problem (VRP) using Genetic Algorithms implemented with the DEAP framework.

The objective is to minimize the total travel distance for multiple delivery vehicles while visiting all customer locations.

## Features

- Genetic Algorithm Optimization
- Tournament Selection
- Ordered Crossover (OX)
- Shuffle Mutation
- Route Visualization
- Convergence Analysis

## Technologies Used

- Python
- DEAP
- NumPy
- Matplotlib

## Results

| Metric | Value |
|----------|----------|
| Initial Distance | 755.53 |
| Final Distance | 551.08 |
| Improvement | 27.1% |
| Generations | 30 |
| Vehicles | 3 |

## Screenshots

### Convergence Graph

![Convergence Graph](convergence_graph.png)

### Optimized Vehicle Routes

![Best Route](best_route.png)

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python phase4_deap_vrp.py
```

## Author

Bharani

# vehicle-routing-genetic-algorithm
Optimization Solution for Vehicle Routing Problem using Genetic Algorithms and DEAP Framework
