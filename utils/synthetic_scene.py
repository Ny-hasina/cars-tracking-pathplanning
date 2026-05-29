"""
Module: synthetic_scene.py
Générateur de scène synthétique pour tester le pipeline
sans jeu de données réel (KITTI / nuScenes).
"""

import numpy as np
import cv2
import math


class SyntheticVehicle:
    """Véhicule simulé avec trajectoire paramétrique."""

    def __init__(self, x, y, angle, speed, color, width=70, height=38):
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)   # radians
        self.speed = float(speed)   # px/frame
        self.color = color
        self.width = width
        self.height = height
        self.turn_rate = np.random.uniform(-0.015, 0.015)

    def update(self, frame_w: int, frame_h: int):
        self.angle += self.turn_rate
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        # Rebondir sur les bords
        margin = 60
        if self.x < margin or self.x > frame_w - margin:
            self.angle = math.pi - self.angle
        if self.y < margin or self.y > frame_h - margin:
            self.angle = -self.angle
        self.x = np.clip(self.x, margin, frame_w - margin)
        self.y = np.clip(self.y, margin, frame_h - margin)

    @property
    def bbox(self):
        hw = self.width // 2
        hh = self.height // 2
        return [
            int(self.x - hw), int(self.y - hh),
            int(self.x + hw), int(self.y + hh)
        ]

    def draw(self, frame: np.ndarray):
        x1, y1, x2, y2 = self.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, -1)
        # Fenêtres
        cv2.rectangle(frame, (x1+5, y1+5), (x2-5, y1+15), (180, 220, 255), -1)
        # Phares
        cv2.circle(frame, (x1+8, (y1+y2)//2), 4, (250, 230, 100), -1)
        cv2.circle(frame, (x2-8, (y1+y2)//2), 4, (200, 60, 60), -1)


class SyntheticScene:
    """Génère une séquence de frames simulant une scène routière."""

    def __init__(self, width: int = 960, height: int = 540, n_vehicles: int = 5):
        self.width = width
        self.height = height
        self.frame_count = 0
        self.vehicles = self._spawn_vehicles(n_vehicles)

    def _spawn_vehicles(self, n: int) -> list[SyntheticVehicle]:
        vehicles = []
        colors = [
            (60, 120, 200), (200, 80, 60), (60, 180, 60),
            (200, 160, 40), (140, 60, 200), (40, 180, 200)
        ]
        rng = np.random.default_rng(42)
        for i in range(n):
            v = SyntheticVehicle(
                x=rng.uniform(100, self.width - 100),
                y=rng.uniform(100, self.height - 100),
                angle=rng.uniform(0, 2 * math.pi),
                speed=rng.uniform(1.5, 4.0),
                color=colors[i % len(colors)],
            )
            vehicles.append(v)
        return vehicles

    def next_frame(self) -> tuple[np.ndarray, list[dict]]:
        """
        Génère la prochaine frame et retourne les détections ground-truth.
        """
        # Fond routier
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (50, 55, 45)  # Asphalte

        # Lignes de route
        for lx in range(0, self.width, 80):
            cv2.line(frame, (lx, 0), (lx, self.height), (60, 65, 55), 1)
        for ly in range(0, self.height, 60):
            cv2.line(frame, (0, ly), (self.width, ly), (60, 65, 55), 1)

        # Marquages centraux
        for lx in range(0, self.width, 100):
            cv2.line(frame, (lx, self.height//2 - 2), (lx + 50, self.height//2 - 2), (200, 200, 150), 2)

        # Mettre à jour et dessiner les véhicules
        detections = []
        for v in self.vehicles:
            v.update(self.width, self.height)
            v.draw(frame)
            x1, y1, x2, y2 = v.bbox
            # Ajouter du bruit à la bbox pour simuler les erreurs de détection
            noise = np.random.randint(-5, 6, 4)
            detections.append({
                'bbox': [
                    max(0, x1 + noise[0]),
                    max(0, y1 + noise[1]),
                    min(self.width, x2 + noise[2]),
                    min(self.height, y2 + noise[3]),
                ],
                'class_id': 2,
                'label': 'car',
                'conf': round(np.random.uniform(0.75, 0.97), 2),
            })

        self.frame_count += 1
        return frame, detections
