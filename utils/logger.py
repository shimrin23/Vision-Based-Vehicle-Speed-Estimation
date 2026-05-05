import csv
import cv2
import os
from datetime import datetime

class ViolationLogger:
    def __init__(self, log_file="data/violations/log.csv"):
        self.log_file = log_file
        # Initialize CSV header if it doesn't exist
        if not os.path.exists(self.log_file):
            with open(self.log_file, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Track_ID", "Speed_kmh", "Snapshot_Path"])
                
    def log(self, track_id, speed, frame, bbox):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_filename = f"data/violations/{timestamp}_ID{track_id}.jpg"
        
        # 1. Add Padding around the bounding box (e.g., 80 pixels)
        padding = 80
        frame_height, frame_width = frame.shape[:2]
        
        x1, y1, x2, y2 = bbox
        
        # Expand the crop while ensuring we don't go outside the frame boundaries
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(frame_width, x2 + padding)
        y2 = min(frame_height, y2 + padding)
        
        vehicle_crop = frame[y1:y2, x1:x2]
        
        if vehicle_crop.size > 0:
            # 2. Scale up the image by 2.5x to make it larger and easier to read
            vehicle_crop = cv2.resize(vehicle_crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(snapshot_filename, vehicle_crop)
            
        with open(self.log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, round(speed, 2), snapshot_filename])