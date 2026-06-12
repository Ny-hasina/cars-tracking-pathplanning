# 🚗 Autonomous Driving — Cars Tracking & Path Planning

Projet académique Python 3.11 — Pipeline complet de conduite autonome.

---

## Structure du projet

```
autonomous_driving/
├── main.py                  ← Point d'entrée principal (vidéo temps-réel)
├── demo_static.py           ← Démo statique sans affichage (export PNG)
├── requirements.txt
│
├── perception/              ── Membre ABOUBAKARI — Perception & Tracking
│   ├── detector.py          ← Détection YOLOv8 (fallback simulateur)
│   ├── tracker.py           ← Suivi multi-objets DeepSORT-like
│   └── kalman_filter.py     ← Filtre de Kalman [x, y, vx, vy]
│
├── planning/                ── Membre ANDRIANJAKA — Path Planning & Contrôle
│   ├── occupancy_grid.py    ← Grille d'occupation avec inflation
│   ├── astar.py             ← Algorithme A* (4/8-connexité)
│   └── trajectory.py        ← Splines cubiques + métriques
│
└── utils/
    ├── visualizer.py        ← Overlays OpenCV (HUD, tracks, trajectoire)
    └── synthetic_scene.py   ← Scène synthétique pour tests sans dataset
```

---

## Installation

```bash
# Python 3.11 requis
pip install -r requirements.txt
```

### Dépendances principales

| Lib | Rôle |
|-----|------|
| `opencv-python` | Capture vidéo, dessin, affichage |
| `numpy` | Matrices, calculs vectoriels |
| `scipy` | Splines cubiques (CubicSpline) |
| `matplotlib` | Visualisation statique / métriques |
| `ultralytics` | YOLOv8 (optionnel — fallback auto) |

---

## Utilisation

### Démo rapide (scène synthétique, export PNG)
```bash
python demo_static.py
# → output/demo_pipeline.png
```

### Pipeline temps-réel (scène synthétique)
```bash
python main.py
# Touches: 'q' quitter | 'g' changer le goal
```

### Avec une vidéo réelle (KITTI, nuScenes…)
```bash
python main.py --video chemin/vers/video.mp4
```

### Enregistrer la sortie
```bash
python main.py --save --frames 500
# → output/output.mp4
```

---

## Architecture du pipeline

```
Frame vidéo
    │
    ▼
[Membre ABOUBAKARI] Détection (YOLOv8 / simulateur)
    │  bbox, class, conf
    ▼
[Membre ABOUBAKARI] Tracker multi-objets
    │  IoU matching + Filtre de Kalman
    │  → position, vitesse estimée (km/h)
    ▼
[Membre ANDRIANJAKA] Grille d'occupation
    │  Obstacles + zone de sécurité (inflation morphologique)
    ▼
[Membre ANDRIANJAKA] Planification A*
    │  Chemin discret ego → goal
    ▼
[Membre ANDRIANJAKA] Splines cubiques
    │  Trajectoire lisse + métriques
    ▼
[Visu] Composition OpenCV
    → Affichage / MP4
```

---

## Métriques implémentées

### Tracking (Membre A — MOTA/MOTP-compatible)
- Estimation de vitesse (km/h) par dérivée Kalman
- Estimation de direction (vecteur vx, vy)
- Historique de trajectoire par objet (50 frames)

### Path Planning (Membre B)
| Métrique | Description |
|----------|-------------|
| `length_px` | Longueur totale de la trajectoire |
| `mean_jerk` | Dérivée de l'accélération (douceur) |
| `estimated_time_s` | Temps d'arrivée estimé (ETA) |
| `num_waypoints` | Nombre de points de la trajectoire |

---

## Jeux de données compatibles

| Dataset | Utilisation |
|---------|-------------|
| **KITTI** | `--video kitti_road.mp4` |
| **nuScenes** | Exporter frames en MP4 |
| **Waymo Open** | Idem |
| **Simulateur** | Mode par défaut (sans argument) |

---

## Références

- DeepSORT: Wojke et al., 2017
- A* Hart, Nilsson, Raphael, 1968
- YOLOv8: Ultralytics, 2023
- Kalman Filter: Welch & Bishop, 2006
