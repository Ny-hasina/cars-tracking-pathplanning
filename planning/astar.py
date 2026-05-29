"""
Module: astar.py
Membre B — Path Planning & Contrôle
Algorithme A* pour la planification de trajectoire
"""

import heapq
import numpy as np
from planning.occupancy_grid import OccupancyGrid


def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Distance euclidienne (heuristique admissible pour A*)."""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def astar(
    grid: OccupancyGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    allow_diagonal: bool = True,
) -> list[tuple[int, int]] | None:
    """
    Algorithme A* sur la grille d'occupation.

    Args:
        grid: Grille d'occupation
        start: (x, y) de départ
        goal: (x, y) d'arrivée
        allow_diagonal: Autoriser les mouvements diagonaux

    Returns:
        Chemin [(x0,y0), ..., (xn,yn)] ou None si impossible
    """
    if not grid.is_free(*start):
        # Chercher le point libre le plus proche du start
        start = _nearest_free(grid, start)
        if start is None:
            return None

    if not grid.is_free(*goal):
        goal = _nearest_free(grid, goal)
        if goal is None:
            return None

    # Voisins: 4 ou 8 directions
    if allow_diagonal:
        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]
        costs = [1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414]
    else:
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        costs = [1.0, 1.0, 1.0, 1.0]

    open_set: list[tuple[float, tuple[int, int]]] = []
    heapq.heappush(open_set, (0.0, start))

    came_from: dict[tuple, tuple] = {}
    g_score: dict[tuple, float] = {start: 0.0}
    f_score: dict[tuple, float] = {start: heuristic(start, goal)}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            return _reconstruct(came_from, current)

        for (dx, dy), cost in zip(neighbors, costs):
            neighbor = (current[0] + dx, current[1] + dy)

            if not grid.is_free(*neighbor):
                continue

            tentative_g = g_score[current] + cost

            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None  # Aucun chemin trouvé


def _reconstruct(came_from: dict, current: tuple) -> list[tuple]:
    """Reconstruit le chemin depuis le dictionnaire came_from."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _nearest_free(grid: OccupancyGrid, point: tuple[int, int], max_radius: int = 30):
    """Cherche la cellule libre la plus proche d'un point."""
    x, y = point
    for r in range(1, max_radius):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                nx, ny = x + dx, y + dy
                if grid.is_free(nx, ny):
                    return (nx, ny)
    return None
