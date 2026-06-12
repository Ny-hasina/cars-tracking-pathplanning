import numpy as np
import cv2


class OccupancyGrid:
    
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
        
        self.width = width_px
        self.height = height_px
        self.resolution = resolution
        self.inflation_radius = inflation_radius
        self.grid = np.zeros((height_px, width_px), dtype=np.uint8)

    def reset(self):
        self.grid[:] = self.FREE

    def mark_obstacle(self, x1: int, y1: int, x2: int, y2: int):
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(self.width - 1, x2)
        y2 = min(self.height - 1, y2)
        self.grid[y1:y2, x1:x2] = self.OCCUPIED

    def inflate(self):
        
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.inflation_radius * 2 + 1, self.inflation_radius * 2 + 1)
        )
        occupied_mask = (self.grid == self.OCCUPIED).astype(np.uint8)
        dilated = cv2.dilate(occupied_mask, kernel)

        inflation_mask = (dilated == 1) & (self.grid != self.OCCUPIED)
        self.grid[inflation_mask] = self.INFLATED

    def update_from_tracks(self, tracks: list, ego_bbox: list | None = None):
        
        self.reset()

        border = 10
        self.grid[:border, :] = self.OCCUPIED
        self.grid[-border:, :] = self.OCCUPIED
        self.grid[:, :border] = self.OCCUPIED
        self.grid[:, -border:] = self.OCCUPIED

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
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
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid[y, x] == self.FREE

    def to_display(self) -> np.ndarray:
        display = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        display[self.grid == self.FREE] = (40, 40, 40)
        display[self.grid == self.INFLATED] = (0, 100, 200)
        display[self.grid == self.OCCUPIED] = (0, 0, 220)
        return display
