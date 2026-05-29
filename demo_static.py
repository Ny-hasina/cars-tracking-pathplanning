"""
demo_static.py
Démo statique — génère une image de synthèse du pipeline complet
(sans OpenCV display, pour CI / export PNG)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

from planning.occupancy_grid import OccupancyGrid
from planning.astar import astar
from planning.trajectory import smooth_path, compute_metrics
from perception.tracker import Track, MultiObjectTracker
from utils.synthetic_scene import SyntheticScene

# ── Paramètres ─────────────────────────────────────────────────────
W, H = 960, 540
EGO   = (W // 2, H - 70)
GOAL  = (W // 2, 70)
N_VEH = 5
FRAMES = 80   # Simuler N frames pour avoir des tracks stables


def run_demo():
    print("[Demo] Génération de la scène synthétique...")
    scene = SyntheticScene(W, H, n_vehicles=N_VEH)
    tracker = MultiObjectTracker(iou_threshold=0.3, max_misses=8, min_hits=2, dt=1/30)
    occ_grid = OccupancyGrid(W, H, resolution=0.05, inflation_radius=25)

    active_tracks = []
    for i in range(FRAMES):
        frame, detections = scene.next_frame()
        active_tracks = tracker.update(detections)

    print(f"[Demo] {len(active_tracks)} tracks actifs après {FRAMES} frames")

    # Grille d'occupation finale
    occ_grid.update_from_tracks(active_tracks)

    # Planification A*
    print("[Demo] Calcul A*...")
    raw_path = astar(occ_grid, EGO, GOAL)
    smooth_traj = None
    metrics = {}
    if raw_path:
        smooth_traj = smooth_path(raw_path, num_points=300, downsample=4)
        metrics = compute_metrics(smooth_traj, dt=1/30)
        print(f"[Demo] Trajectoire: {metrics}")
    else:
        print("[Demo] Aucun chemin trouvé (obstacles bloquants)")

    # ── Visualisation Matplotlib ────────────────────────────────────
    fig = plt.figure(figsize=(16, 10), facecolor='#0d0d14')
    fig.suptitle(
        'AUTONOMOUS DRIVING — Cars Tracking & Path Planning',
        color='#00ffb4', fontsize=15, fontweight='bold', y=0.97
    )

    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3,
                          left=0.04, right=0.97, top=0.92, bottom=0.06)

    ax_main  = fig.add_subplot(gs[:, :2])   # Grande vue principale
    ax_grid  = fig.add_subplot(gs[0, 2])    # Grille d'occupation
    ax_traj  = fig.add_subplot(gs[1, 2])    # Trajectoire lissée seule

    # ── Vue principale ──────────────────────────────────────────────
    ax_main.set_facecolor('#1a1a2e')
    ax_main.set_xlim(0, W)
    ax_main.set_ylim(H, 0)
    ax_main.set_aspect('equal')
    ax_main.set_title('Pipeline complet — Tracking + Path Planning', color='white', fontsize=11)

    # Fond route
    road = patches.Rectangle((0, 0), W, H, color='#2a2d28', zorder=0)
    ax_main.add_patch(road)
    for lx in range(0, W, 80):
        ax_main.axvline(lx, color='#3a3d38', lw=0.5, zorder=1)
    for ly in range(0, H, 60):
        ax_main.axhline(ly, color='#3a3d38', lw=0.5, zorder=1)

    # Grille d'occupation overlay
    grid_data = occ_grid.grid
    occ_img = np.ones((H, W, 4), dtype=float)
    occ_img[..., :3] = 0.12
    occ_img[..., 3] = 0.0
    inflated_mask = grid_data == OccupancyGrid.INFLATED
    occupied_mask = grid_data == OccupancyGrid.OCCUPIED
    occ_img[inflated_mask] = [0.1, 0.4, 0.9, 0.35]
    occ_img[occupied_mask] = [0.9, 0.1, 0.1, 0.6]
    ax_main.imshow(occ_img, origin='upper', extent=[0, W, H, 0], zorder=2)

    # A* brut
    if raw_path:
        px = [p[0] for p in raw_path]
        py = [p[1] for p in raw_path]
        ax_main.plot(px, py, color='#555577', lw=0.8, alpha=0.6, label='A* brut', zorder=3)

    # Trajectoire lissée
    if smooth_traj is not None:
        ax_main.plot(smooth_traj[:, 0], smooth_traj[:, 1],
                     color='#00d4ff', lw=2.5, label='Spline lissée', zorder=4)

    # Véhicules trackés
    for track in active_tracks:
        x1, y1, x2, y2 = track.bbox
        r, g, b = [c/255 for c in track.color]
        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=1.5, edgecolor=(r,g,b), facecolor=(r,g,b,0.25), zorder=5
        )
        ax_main.add_patch(rect)
        cx, cy = track.center
        vx, vy = track.velocity
        ax_main.annotate('', xy=(cx+vx*4, cy+vy*4), xytext=(cx, cy),
                         arrowprops=dict(arrowstyle='->', color=(r,g,b), lw=1.2), zorder=6)
        ax_main.text(x1, y1-5, f'ID:{track.id} {track.speed_kph:.0f}km/h',
                     color=(r,g,b), fontsize=7, zorder=7)
        # Historique
        if len(track.history) > 1:
            hx = [p[0] for p in track.history]
            hy = [p[1] for p in track.history]
            ax_main.plot(hx, hy, color=(r,g,b), lw=0.7, alpha=0.5, zorder=4)

    # Ego
    ax_main.plot(*EGO, 'o', color='#00ff7a', ms=12, zorder=8)
    ax_main.text(EGO[0]+14, EGO[1], 'EGO', color='#00ff7a', fontsize=8, zorder=8)

    # Goal
    ax_main.plot(*GOAL, 'x', color='#ff3d7a', ms=14, mew=2.5, zorder=8)
    ax_main.plot(*GOAL, 'o', color='#ff3d7a', ms=18, fillstyle='none', zorder=8)
    ax_main.text(GOAL[0]+14, GOAL[1]+5, 'GOAL', color='#ff3d7a', fontsize=8, zorder=8)

    ax_main.legend(loc='lower right', facecolor='#1a1a2e', edgecolor='#444', 
                   labelcolor='white', fontsize=8)
    ax_main.tick_params(colors='#888')
    for spine in ax_main.spines.values():
        spine.set_edgecolor('#333')

    # ── Grille d'occupation ─────────────────────────────────────────
    ax_grid.set_facecolor('#0d0d14')
    grid_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    grid_rgb[grid_data == OccupancyGrid.FREE]     = [30, 35, 30]
    grid_rgb[grid_data == OccupancyGrid.INFLATED] = [30, 100, 200]
    grid_rgb[grid_data == OccupancyGrid.OCCUPIED] = [200, 40, 40]
    ax_grid.imshow(grid_rgb, origin='upper')
    if raw_path:
        ax_grid.plot([p[0] for p in raw_path], [p[1] for p in raw_path],
                     color='cyan', lw=1, alpha=0.8)
    ax_grid.plot(*EGO,  'o', color='#00ff7a', ms=6)
    ax_grid.plot(*GOAL, 'x', color='#ff3d7a', ms=8, mew=2)
    ax_grid.set_title('Grille d\'occupation + A*', color='white', fontsize=9)
    ax_grid.axis('off')

    # Légende grille
    from matplotlib.patches import Patch
    legend_els = [
        Patch(fc='#1e231e', label='Libre'),
        Patch(fc='#1e64c8', label='Zone sécurité'),
        Patch(fc='#c82828', label='Obstacle'),
    ]
    ax_grid.legend(handles=legend_els, loc='lower right', facecolor='#0d0d14',
                   edgecolor='#333', labelcolor='white', fontsize=7)

    # ── Trajectoire lissée ──────────────────────────────────────────
    ax_traj.set_facecolor('#0d0d14')
    ax_traj.set_title('Trajectoire lissée (splines)', color='white', fontsize=9)
    if smooth_traj is not None:
        n = len(smooth_traj)
        colors = plt.cm.cool(np.linspace(0, 1, n-1))
        for i in range(n-1):
            ax_traj.plot(
                smooth_traj[i:i+2, 0], smooth_traj[i:i+2, 1],
                color=colors[i], lw=2
            )
        ax_traj.plot(*EGO,  'o', color='#00ff7a', ms=8, label='Start')
        ax_traj.plot(*GOAL, 'x', color='#ff3d7a', ms=10, mew=2, label='Goal')
        ax_traj.legend(facecolor='#0d0d14', edgecolor='#444',
                       labelcolor='white', fontsize=8)

        # Métriques en texte
        mtext = (
            f"Longueur : {metrics.get('length_px',0):.0f} px\n"
            f"Jerk moy : {metrics.get('mean_jerk',0):.3f}\n"
            f"ETA      : {metrics.get('estimated_time_s',0):.2f} s\n"
            f"Waypoints: {metrics.get('num_waypoints',0)}"
        )
        ax_traj.text(0.03, 0.03, mtext, transform=ax_traj.transAxes,
                     color='#aaffcc', fontsize=8, va='bottom',
                     bbox=dict(fc='#0d0d14', ec='#334', alpha=0.8))

    ax_traj.set_xlim(0, W)
    ax_traj.set_ylim(H, 0)
    ax_traj.tick_params(colors='#888')
    for spine in ax_traj.spines.values():
        spine.set_edgecolor('#333')

    # ── Sauvegarde ──────────────────────────────────────────────────
    out_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'demo_pipeline.png')
    plt.savefig(out_path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print(f"[Demo] Image sauvegardée: {out_path}")
    return out_path


if __name__ == '__main__':
    run_demo()
