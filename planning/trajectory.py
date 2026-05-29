"""
Module: trajectory.py
Membre B — Path Planning & Contrôle
Génération d'une trajectoire lisse par splines cubiques
et calcul des métriques (longueur, jerk, temps estimé)
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d


def smooth_path(
    path: list[tuple[int, int]],
    num_points: int = 200,
    downsample: int = 5,
) -> np.ndarray | None:
    """
    Lisse un chemin A* discret avec des splines cubiques.

    Args:
        path: Liste de (x, y) issus de A*
        num_points: Nombre de points de la trajectoire lissée
        downsample: Ré-échantillonnage du chemin brut (1 point sur N)

    Returns:
        Array (N, 2) de la trajectoire lisse, ou None si impossible
    """
    if path is None or len(path) < 4:
        return np.array(path) if path else None

    # Sous-échantillonnage pour éviter les oscillations
    sampled = path[::downsample]
    if len(sampled) < 4:
        sampled = path  # trop court, on garde tout

    xs = np.array([p[0] for p in sampled], dtype=float)
    ys = np.array([p[1] for p in sampled], dtype=float)

    # Paramètre t = distance curviligne cumulée
    dists = np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)
    t = np.concatenate(([0], np.cumsum(dists)))

    # Supprimer les doublons éventuels
    _, unique_idx = np.unique(t, return_index=True)
    t = t[unique_idx]
    xs = xs[unique_idx]
    ys = ys[unique_idx]

    if len(t) < 4:
        return np.array(path)

    cs_x = CubicSpline(t, xs)
    cs_y = CubicSpline(t, ys)

    t_fine = np.linspace(t[0], t[-1], num_points)
    smooth_x = cs_x(t_fine)
    smooth_y = cs_y(t_fine)

    return np.column_stack([smooth_x, smooth_y])


def compute_metrics(trajectory: np.ndarray, dt: float = 0.033) -> dict:
    """
    Calcule les métriques de la trajectoire.

    Args:
        trajectory: Array (N, 2) de la trajectoire lisse
        dt: Pas de temps entre deux points (s)

    Returns:
        Dict avec longueur, vitesse moyenne, jerk moyen, temps estimé
    """
    if trajectory is None or len(trajectory) < 3:
        return {}

    # Longueur totale
    diffs = np.diff(trajectory, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    total_length = float(np.sum(seg_lengths))

    # Vitesses (px/s)
    velocities = seg_lengths / dt

    # Accélérations (px/s²)
    accels = np.diff(velocities) / dt

    # Jerk (px/s³) — dérivée de l'accélération
    jerks = np.diff(accels) / dt
    mean_jerk = float(np.mean(np.abs(jerks))) if len(jerks) > 0 else 0.0

    # Temps estimé
    avg_speed = float(np.mean(velocities)) if len(velocities) > 0 else 1.0
    estimated_time = total_length / avg_speed if avg_speed > 0 else 0.0

    return {
        'length_px': round(total_length, 1),
        'avg_speed_px_s': round(avg_speed, 1),
        'mean_jerk': round(mean_jerk, 3),
        'estimated_time_s': round(estimated_time, 2),
        'num_waypoints': len(trajectory),
    }
