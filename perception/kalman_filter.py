"""
Module: kalman_filter.py
Membre A — Perception & Tracking
Filtre de Kalman pour le suivi de véhicules
"""

import numpy as np


class KalmanFilter:
    """
    Filtre de Kalman pour le suivi d'un objet en 2D.
    État: [x, y, vx, vy] — position + vitesse
    Mesure: [x, y] — position uniquement (depuis la détection)
    """

    def __init__(self, dt: float = 0.1):
        """
        Args:
            dt: Pas de temps (en secondes) entre deux frames
        """
        self.dt = dt

        # --- Matrice de transition d'état (F) ---
        # x_{k} = F * x_{k-1}
        # [x ]   [1 0 dt  0] [x ]
        # [y ]   [0 1  0 dt] [y ]
        # [vx] = [0 0  1  0] [vx]
        # [vy]   [0 0  0  1] [vy]
        self.F = np.array([
            [1, 0, dt,  0],
            [0, 1,  0, dt],
            [0, 0,  1,  0],
            [0, 0,  0,  1]
        ], dtype=float)

        # --- Matrice d'observation (H) ---
        # z_k = H * x_k  → on mesure seulement x, y
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        # --- Covariance du bruit de processus (Q) ---
        q = 0.1
        self.Q = np.eye(4, dtype=float) * q

        # --- Covariance du bruit de mesure (R) ---
        r = 5.0  # pixels² — incertitude de la détection
        self.R = np.eye(2, dtype=float) * r

        # --- État initial ---
        self.x = np.zeros((4, 1), dtype=float)   # [x, y, vx, vy]
        self.P = np.eye(4, dtype=float) * 500     # Incertitude initiale large

    def initialize(self, x: float, y: float):
        """Initialise l'état avec une première mesure."""
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=float)
        self.P = np.eye(4, dtype=float) * 500

    def predict(self) -> np.ndarray:
        """
        Étape de prédiction.
        Retourne l'état prédit [x, y, vx, vy].
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """
        Étape de mise à jour avec la mesure z = [x, y].
        Retourne l'état mis à jour.
        """
        z = z.reshape(2, 1)
        # Innovation
        y_innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Gain de Kalman
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # Mise à jour
        self.x = self.x + K @ y_innov
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P
        return self.x.copy()

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0, 0]), float(self.x[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2, 0]), float(self.x[3, 0])

    @property
    def speed(self) -> float:
        vx, vy = self.velocity
        return float(np.sqrt(vx**2 + vy**2))
