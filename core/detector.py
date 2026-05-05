import cv2
import numpy as np
from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, weights_path, conf_threshold, target_classes):
        # Load the YOLO model once when the class is initialized
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes

    def get_roi_mask(self, frame_shape, polygon_coords):
        """Creates a black mask with a white polygon for the Region of Interest."""
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        polygon = np.array([polygon_coords], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        return mask

    def detect(self, frame, polygon_coords):
        """Runs YOLO only inside the ROI mask and returns formatted detections."""
        # Apply ROI mask
        mask = self.get_roi_mask(frame.shape, polygon_coords)
        roi_frame = cv2.bitwise_and(frame, frame, mask=mask)

        # Run YOLO inference
        results = self.model(roi_frame, classes=self.target_classes, conf=self.conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Format: ([left, top, width, height], confidence, class)
                # This is the exact format required by the deep-sort-realtime library
                w = x2 - x1
                h = y2 - y1
                detections.append(([x1, y1, w, h], conf, cls))
                
        return detections