"""
Module: visualizer.py
Utilitaires de visualisation OpenCV + Matplotlib
"""

import cv2
import numpy as np


PALETTE = {
    'bg':        (20,  20,  30),
    'ego':       (0,  220,  80),
    'track':     (255, 180,  0),
    'path':      (0,  180, 255),
    'smooth':    (0,  255, 180),
    'goal':      (255,  60, 120),
    'obstacle':  (60,  60, 200),
    'text':      (240, 240, 240),
    'warning':   (0,   80, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_frame(
    frame: np.ndarray,
    tracks: list,
    ego_pos: tuple[float, float],
    goal_pos: tuple[float, float] | None,
    smooth_traj: np.ndarray | None,
    astar_path: list | None,
    metrics: dict,
) -> np.ndarray:
    """
    Compose l'image finale avec tous les overlays.
    """
    out = frame.copy()

    # --- Trajectoire A* brute ---
    if astar_path and len(astar_path) > 1:
        pts = np.array(astar_path, dtype=np.int32)
        for i in range(len(pts) - 1):
            cv2.line(out, tuple(pts[i]), tuple(pts[i+1]), (100, 100, 100), 1)

    # --- Trajectoire lissée ---
    if smooth_traj is not None and len(smooth_traj) > 1:
        pts = smooth_traj.astype(np.int32)
        for i in range(len(pts) - 1):
            cv2.line(out, tuple(pts[i]), tuple(pts[i+1]), PALETTE['smooth'], 2)
        # Flèche finale
        if len(pts) > 5:
            cv2.arrowedLine(
                out,
                tuple(pts[-5]), tuple(pts[-1]),
                PALETTE['smooth'], 2, tipLength=0.3
            )

    # --- Véhicules trackés ---
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        color = track.color
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"ID:{track.id} {track.speed_kph:.0f}km/h"
        cv2.putText(out, label, (x1, y1 - 5), FONT, 0.45, color, 1)

        # Trajectoire passée
        if len(track.history) > 1:
            hist = np.array(track.history, dtype=np.int32)
            for i in range(len(hist) - 1):
                alpha = (i + 1) / len(hist)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(out, tuple(hist[i]), tuple(hist[i+1]), c, 1)

        # Vecteur vitesse
        cx, cy = int(track.center[0]), int(track.center[1])
        vx, vy = track.velocity
        scale = 3
        cv2.arrowedLine(
            out,
            (cx, cy),
            (int(cx + vx * scale), int(cy + vy * scale)),
            color, 1, tipLength=0.4
        )

    # --- Ego-véhicule ---
    ex, ey = int(ego_pos[0]), int(ego_pos[1])
    cv2.circle(out, (ex, ey), 10, PALETTE['ego'], -1)
    cv2.circle(out, (ex, ey), 12, (255, 255, 255), 1)
    cv2.putText(out, "EGO", (ex + 13, ey + 4), FONT, 0.45, PALETTE['ego'], 1)

    # --- Goal ---
    if goal_pos:
        gx, gy = int(goal_pos[0]), int(goal_pos[1])
        cv2.drawMarker(out, (gx, gy), PALETTE['goal'], cv2.MARKER_CROSS, 20, 2)
        cv2.circle(out, (gx, gy), 15, PALETTE['goal'], 1)
        cv2.putText(out, "GOAL", (gx + 16, gy + 5), FONT, 0.45, PALETTE['goal'], 1)

    # --- HUD métriques ---
    _draw_hud(out, tracks, metrics)

    return out


def _draw_hud(frame: np.ndarray, tracks: list, metrics: dict):
    """Affiche le HUD (Head-Up Display) en bas de l'image."""
    h, w = frame.shape[:2]
    hud_h = 80
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    n_tracks = len(tracks)
    length = metrics.get('length_px', 0)
    jerk = metrics.get('mean_jerk', 0)
    eta = metrics.get('estimated_time_s', 0)

    lines = [
        f"Véhicules suivis: {n_tracks}",
        f"Longueur traj.: {length:.0f}px  |  Jerk moy.: {jerk:.2f}  |  ETA: {eta:.1f}s",
    ]

    y_start = h - hud_h + 22
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (12, y_start + i * 26),
            FONT, 0.5, PALETTE['text'], 1
        )

    # Barre de titre
    cv2.putText(
        frame, "AUTONOMOUS DRIVING — Tracking + Path Planning",
        (12, 22), FONT, 0.5, PALETTE['smooth'], 1
    )


def draw_occupancy_overlay(frame: np.ndarray, grid_display: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Fusionne la grille d'occupation sur la frame."""
    mask = np.any(grid_display > 0, axis=2)
    out = frame.copy()
    out[mask] = cv2.addWeighted(frame, 1 - alpha, grid_display, alpha, 0)[mask]
    return out
