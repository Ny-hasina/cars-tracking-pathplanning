"""
==========================================================
  AUTONOMOUS DRIVING — Cars Tracking + Path Planning
  Python 3.11 | OpenCV | NumPy | SciPy | Matplotlib
==========================================================

Membre A — Perception & Tracking
  - Détection: YOLOv8 (ou simulateur si indisponible)
  - Suivi:     DeepSORT-like + Filtre de Kalman
  - Estimation vitesse & direction

Membre B — Path Planning & Contrôle
  - Grille d'occupation (occupancy grid)
  - Planification A*
  - Trajectoire lisse (splines cubiques)
  - Métriques: longueur, jerk, ETA

Usage:
  python main.py                    → scène synthétique
  python main.py --video path.mp4   → vidéo réelle
  python main.py --save             → enregistre output.mp4
  python main.py --frames 300       → nombre de frames
"""

import argparse
import sys
import cv2
import numpy as np

# --- Imports internes ---
from perception.tracker import MultiObjectTracker
from perception.detector import YOLODetector
from planning.occupancy_grid import OccupancyGrid
from planning.astar import astar
from planning.trajectory import smooth_path, compute_metrics
from utils.visualizer import draw_frame, draw_occupancy_overlay
from utils.synthetic_scene import SyntheticScene


# ── Configuration ──────────────────────────────────────────────────

WIDTH, HEIGHT = 960, 540
FPS = 30
EGO_START = (WIDTH // 2, HEIGHT - 60)   # Position initiale de l'ego-véhicule
GOAL_POS  = (WIDTH // 2, 60)            # Destination (haut de l'image)


def parse_args():
    p = argparse.ArgumentParser(description="Autonomous Driving Pipeline")
    p.add_argument('--video',  type=str, default=None, help="Chemin vers une vidéo réelle")
    p.add_argument('--save',   action='store_true',    help="Sauvegarder la sortie en MP4")
    p.add_argument('--frames', type=int, default=300,  help="Nombre de frames à traiter")
    p.add_argument('--no-display', action='store_true', help="Désactiver l'affichage (batch)")
    return p.parse_args()


# ── Pipeline principal ─────────────────────────────────────────────

def run(args):
    # --- Source vidéo ---
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[Erreur] Impossible d'ouvrir: {args.video}")
            sys.exit(1)
        use_synthetic = False
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    else:
        print("[Info] Aucune vidéo fournie → scène synthétique")
        scene = SyntheticScene(WIDTH, HEIGHT, n_vehicles=5)
        use_synthetic = True
        w, h = WIDTH, HEIGHT

    # --- Modules ---
    detector = YOLODetector(conf_threshold=0.4)
    tracker  = MultiObjectTracker(iou_threshold=0.3, max_misses=8, min_hits=2, dt=1/FPS)
    occ_grid = OccupancyGrid(w, h, resolution=0.05, inflation_radius=25)

    # --- Sortie vidéo ---
    writer = None
    if args.save:
        import os
        out_dir = os.path.join(os.path.dirname(__file__), 'output')
        os.makedirs(out_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(os.path.join(out_dir, 'output.mp4'), fourcc, FPS, (w, h))
        print("[Info] Sauvegarde → output/output.mp4")

    # --- Ego et goal ---
    ego_pos  = (float(EGO_START[0]), float(EGO_START[1]))
    goal_pos = (float(GOAL_POS[0]),  float(GOAL_POS[1]))

    # Buffers pour la replanification (A* toutes les N frames)
    smooth_traj = None
    astar_path  = None
    metrics     = {}
    replan_every = 10  # Replanifier toutes les 10 frames
    frame_idx   = 0

    print(f"[Info] Pipeline démarré — {args.frames} frames")
    print("       Appuyez sur 'q' pour quitter, 'g' pour changer le goal")

    while frame_idx < args.frames:
        # 1. Acquérir la frame
        if use_synthetic:
            frame, detections = scene.next_frame()
        else:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (w, h))
            detections = detector.detect(frame)

        # 2. Suivi multi-objets (Membre A)
        active_tracks = tracker.update(detections)

        # 3. Grille d'occupation (Membre B)
        occ_grid.update_from_tracks(active_tracks)
        grid_display = occ_grid.to_display()

        # 4. Replanification A* (Membre B) — toutes les N frames
        if frame_idx % replan_every == 0:
            start_cell = (int(ego_pos[0]), int(ego_pos[1]))
            goal_cell  = (int(goal_pos[0]), int(goal_pos[1]))
            raw_path = astar(occ_grid, start_cell, goal_cell)

            if raw_path:
                astar_path  = raw_path
                smooth_traj = smooth_path(raw_path, num_points=300, downsample=4)
                metrics     = compute_metrics(smooth_traj, dt=1/FPS) if smooth_traj is not None else {}
            else:
                # Pas de chemin → chercher goal alternatif
                astar_path  = None
                smooth_traj = None
                metrics     = {}

        # 5. Composition visuelle
        out = draw_occupancy_overlay(frame, grid_display, alpha=0.25)
        out = draw_frame(
            out,
            active_tracks,
            ego_pos,
            goal_pos,
            smooth_traj,
            astar_path,
            metrics,
        )

        # 6. Affichage
        if not args.no_display:
            cv2.imshow("Autonomous Driving — Tracking + Path Planning", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('g'):
                # Clic simulé: nouveau goal aléatoire
                goal_pos = (
                    float(np.random.randint(100, w - 100)),
                    float(np.random.randint(50, h // 2)),
                )
                print(f"[Info] Nouveau goal: {goal_pos}")

        # 7. Sauvegarde
        if writer:
            writer.write(out)

        frame_idx += 1

        # Log console périodique
        if frame_idx % 50 == 0:
            n = len(active_tracks)
            l = metrics.get('length_px', 0)
            eta = metrics.get('estimated_time_s', 0)
            print(f"  Frame {frame_idx:4d} | Tracks: {n} | Traj: {l:.0f}px | ETA: {eta:.1f}s")

    # --- Nettoyage ---
    if not use_synthetic:
        cap.release()
    if writer:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    print(f"\n[Done] {frame_idx} frames traitées.")
    if metrics:
        print(f"  Dernière trajectoire:")
        print(f"    Longueur   : {metrics.get('length_px', 0):.0f} px")
        print(f"    Jerk moy.  : {metrics.get('mean_jerk', 0):.3f}")
        print(f"    ETA        : {metrics.get('estimated_time_s', 0):.2f} s")
        print(f"    Waypoints  : {metrics.get('num_waypoints', 0)}")


# ── Entrée ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = parse_args()
    run(args)
