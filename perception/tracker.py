"""
Module: tracker.py
Membre A — Perception & Tracking
Suivi multi-objets avec DeepSORT simplifié + Filtre de Kalman
"""

import numpy as np
from perception.kalman_filter import KalmanFilter


def iou(box1: list, box2: list) -> float:
    """
    Calcule l'Intersection over Union (IoU) entre deux boîtes.
    Format: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / (union + 1e-6)


class Track:
    """Représente un objet suivi avec son historique."""

    _id_counter = 0

    def __init__(self, bbox: list, class_id: int = 0, dt: float = 0.1):
        Track._id_counter += 1
        self.id = Track._id_counter
        self.class_id = class_id
        self.kalman = KalmanFilter(dt=dt)

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.kalman.initialize(cx, cy)

        self.bbox = bbox               # [x1, y1, x2, y2]
        self.hits = 1                  # Nombre de frames associées
        self.misses = 0                # Frames sans association
        self.history: list[tuple] = [(cx, cy)]  # Trajectoire passée
        self.color = self._random_color()

    @staticmethod
    def _random_color() -> tuple[int, int, int]:
        """Couleur unique par track (basée sur seed)."""
        import random
        r = random.randint(50, 255)
        g = random.randint(50, 255)
        b = random.randint(50, 255)
        return (r, g, b)

    def predict(self):
        """Prédit la prochaine position."""
        self.kalman.predict()

    def update(self, bbox: list):
        """Met à jour avec une nouvelle détection."""
        self.bbox = bbox
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.kalman.update(np.array([cx, cy]))
        pos = self.kalman.position
        self.history.append(pos)
        if len(self.history) > 50:
            self.history.pop(0)
        self.hits += 1
        self.misses = 0

    @property
    def center(self) -> tuple[float, float]:
        return self.kalman.position

    @property
    def velocity(self) -> tuple[float, float]:
        return self.kalman.velocity

    @property
    def speed_kph(self) -> float:
        """Vitesse estimée en km/h (calibration approximative: 1px = 0.05m, dt=0.033s)."""
        speed_px_per_s = self.kalman.speed / 0.033
        return speed_px_per_s * 0.05 * 3.6


class MultiObjectTracker:
    """
    Tracker multi-objets basé sur IoU matching + Filtre de Kalman.
    Inspiré de DeepSORT (sans le réseau d'apparence pour simplifier).
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 5,
        min_hits: int = 2,
        dt: float = 0.033,
    ):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.dt = dt
        self.tracks: list[Track] = []

    def update(self, detections: list[dict]) -> list[Track]:
        """
        Met à jour le tracker avec les nouvelles détections.

        Args:
            detections: liste de dicts {'bbox': [x1,y1,x2,y2], 'class_id': int, 'conf': float}

        Returns:
            Liste des tracks actifs (hits >= min_hits)
        """
        # 1. Prédire pour chaque track existant
        for t in self.tracks:
            t.predict()

        # 2. Associer détections ↔ tracks par IoU
        matched, unmatched_dets, unmatched_trks = self._hungarian_match(detections)

        # 3. Mettre à jour les tracks associés
        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx]['bbox'])

        # 4. Créer de nouveaux tracks pour les détections non associées
        for det_idx in unmatched_dets:
            new_track = Track(
                detections[det_idx]['bbox'],
                class_id=detections[det_idx].get('class_id', 0),
                dt=self.dt,
            )
            self.tracks.append(new_track)

        # 5. Incrémenter misses pour les tracks non associés
        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].misses += 1

        # 6. Supprimer les tracks perdus
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        # 7. Retourner seulement les tracks confirmés
        return [t for t in self.tracks if t.hits >= self.min_hits]

    def _hungarian_match(self, detections):
        """Appariement greedy par IoU (simplifié)."""
        if not self.tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self.tracks)))

        # Matrice IoU
        n_det = len(detections)
        n_trk = len(self.tracks)
        iou_matrix = np.zeros((n_det, n_trk), dtype=float)

        for d, det in enumerate(detections):
            for t, trk in enumerate(self.tracks):
                iou_matrix[d, t] = iou(det['bbox'], trk.bbox)

        # Greedy matching
        matched = []
        used_det = set()
        used_trk = set()

        # Trier par IoU décroissant
        pairs = sorted(
            [(iou_matrix[d, t], d, t) for d in range(n_det) for t in range(n_trk)],
            reverse=True
        )

        for score, d, t in pairs:
            if score < self.iou_threshold:
                break
            if d in used_det or t in used_trk:
                continue
            matched.append((d, t))
            used_det.add(d)
            used_trk.add(t)

        unmatched_dets = [d for d in range(n_det) if d not in used_det]
        unmatched_trks = [t for t in range(n_trk) if t not in used_trk]

        return matched, unmatched_dets, unmatched_trks
