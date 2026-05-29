"""
Module: occupancy_grid.py
Membre B — Path Planning & Contrôle
Construction de la grille d'occupation (occupancy grid)
"""

import numpy as np
import cv2


class OccupancyGrid:
    """
    Grille d'occupation 2D représentant l'espace libre / occupé.
    
    Convention:
        0   → libre
        100 → occupé (obstacle)
        50  → zone de sécurité (inflation)
    """

    FREE = 0
    OCCUPIED = 100
    INFLATED = 50

    def __init__(
        self,
        width_px: int,
        height_px: int,
        resolution: float = 1.0,
        inflation_radius: int = 20,
    ):
        """
        Args:
            width_px, height_px: Dimensions en pixels
            resolution: Mètres par pixel (pour affichage / métriques)
            inflation_radius: Rayon d'inflation des obstacles (en pixels)
        """
        self.width = width_px
        self.height = height_px
        self.resolution = resolution
        self.inflation_radius = inflation_radius
        self.grid = np.zeros((height_px, width_px), dtype=np.uint8)

    def reset(self):
        """Réinitialise la grille à vide."""
        self.grid[:] = self.FREE

    def mark_obstacle(self, x1: int, y1: int, x2: int, y2: int):
        """Marque une boîte englobante comme obstacle."""
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(self.width - 1, x2)
        y2 = min(self.height - 1, y2)
        self.grid[y1:y2, x1:x2] = self.OCCUPIED

    def inflate(self):
        """
        Dilate les obstacles pour créer une zone de sécurité.
        Utilise une érosion morphologique sur l'espace libre.
        """
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.inflation_radius * 2 + 1, self.inflation_radius * 2 + 1)
        )
        occupied_mask = (self.grid == self.OCCUPIED).astype(np.uint8)
        dilated = cv2.dilate(occupied_mask, kernel)

        # Zones dilatées mais pas directement occupées → inflated
        inflation_mask = (dilated == 1) & (self.grid != self.OCCUPIED)
        self.grid[inflation_mask] = self.INFLATED

    def update_from_tracks(self, tracks: list, ego_bbox: list | None = None):
        """
        Met à jour la grille à partir des tracks détectés.

        Args:
            tracks: Liste de Track objects
            ego_bbox: Boîte englobante de l'ego-véhicule à exclure
        """
        self.reset()

        # Bordures = obstacles
        border = 10
        self.grid[:border, :] = self.OCCUPIED
        self.grid[-border:, :] = self.OCCUPIED
        self.grid[:, :border] = self.OCCUPIED
        self.grid[:, -border:] = self.OCCUPIED

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            # Exclure l'ego si fourni
            if ego_bbox:
                ecx = (ego_bbox[0] + ego_bbox[2]) / 2
                ecy = (ego_bbox[1] + ego_bbox[3]) / 2
                tcx = (x1 + x2) / 2
                tcy = (y1 + y2) / 2
                if abs(ecx - tcx) < 5 and abs(ecy - tcy) < 5:
                    continue
            self.mark_obstacle(x1, y1, x2, y2)

        self.inflate()

    def is_free(self, x: int, y: int) -> bool:
        """Vérifie si une cellule est libre (navigable)."""
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid[y, x] == self.FREE

    def to_display(self) -> np.ndarray:
        """Convertit la grille en image BGR pour affichage."""
        display = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        display[self.grid == self.FREE] = (40, 40, 40)        # Sombre = libre
        display[self.grid == self.INFLATED] = (0, 100, 200)   # Bleu = zone de sécurité
        display[self.grid == self.OCCUPIED] = (0, 0, 220)     # Rouge = obstacle
        return display
