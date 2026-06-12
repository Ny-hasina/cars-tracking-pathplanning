import numpy as np


class KalmanFilter:
    
    def __init__(self, dt: float = 0.1):
        
        self.dt = dt

        self.F = np.array([
            [1, 0, dt,  0],
            [0, 1,  0, dt],
            [0, 0,  1,  0],
            [0, 0,  0,  1]
        ], dtype=float)

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        q = 0.1
        self.Q = np.eye(4, dtype=float) * q

        r = 5.0
        self.R = np.eye(2, dtype=float) * r

        self.x = np.zeros((4, 1), dtype=float)
        self.P = np.eye(4, dtype=float) * 500

    def initialize(self, x: float, y: float):
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=float)
        self.P = np.eye(4, dtype=float) * 500

    def predict(self) -> np.ndarray:
        
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        
        z = z.reshape(2, 1)

        y_innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R

        K = self.P @ self.H.T @ np.linalg.inv(S)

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
