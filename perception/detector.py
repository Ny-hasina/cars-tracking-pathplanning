"""
Module: detector.py
Membre A — Perception & Tracking
Détection de véhicules avec YOLOv8 (Ultralytics)
Fallback: simulateur de détections pour les tests sans GPU
"""

import numpy as np
import cv2


# Identifiants COCO pour les véhicules
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
}


class YOLODetector:
    """Détecteur de véhicules basé sur YOLOv8."""

    def __init__(self, model_name: str = 'yolov8n.pt', conf_threshold: float = 0.4):
        self.conf_threshold = conf_threshold
        self.model = None
        self._load_model(model_name)

    def _load_model(self, model_name: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_name)
            print(f"[Detector] YOLOv8 chargé: {model_name}")
        except Exception as e:
            print(f"[Detector] YOLO non disponible ({e}), mode simulation activé.")
            self.model = None

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Détecte les véhicules dans une frame.

        Returns:
            Liste de dicts: {'bbox': [x1,y1,x2,y2], 'class_id': int, 'label': str, 'conf': float}
        """
        if self.model is None:
            return self._simulate_detections(frame)

        results = self.model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id not in VEHICLE_CLASSES or conf < self.conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                'bbox': [x1, y1, x2, y2],
                'class_id': cls_id,
                'label': VEHICLE_CLASSES[cls_id],
                'conf': conf,
            })
        return detections

    @staticmethod
    def _simulate_detections(frame: np.ndarray) -> list[dict]:
        """
        Génère des détections simulées pour tester le pipeline
        sans modèle YOLO (utile pour démo / CI).
        """
        h, w = frame.shape[:2]
        # 3 véhicules simulés avec mouvement aléatoire faible
        rng = np.random.default_rng(seed=int(np.sum(frame[:10, :10])) % 1000)
        detections = []
        positions = [(w * 0.25, h * 0.5), (w * 0.55, h * 0.45), (w * 0.75, h * 0.55)]
        for i, (cx, cy) in enumerate(positions):
            cx += rng.uniform(-8, 8)
            cy += rng.uniform(-4, 4)
            bw, bh = 80, 50
            detections.append({
                'bbox': [int(cx - bw/2), int(cy - bh/2), int(cx + bw/2), int(cy + bh/2)],
                'class_id': 2,
                'label': 'car',
                'conf': round(rng.uniform(0.7, 0.95), 2),
            })
        return detections
