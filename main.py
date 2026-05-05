import cv2
import yaml
from core.detector import VehicleDetector
from core.tracker import VehicleTracker
from core.geometry import PerspectiveTransformer
from core.speed_calc import SpeedCalculator
from utils.logger import ViolationLogger
from utils.visualizer import draw_frame

def load_config():
    with open("config/settings.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()
    
    # Initialize Core Modules
    detector = VehicleDetector(cfg['model']['yolo_weights'], cfg['model']['confidence_threshold'], cfg['model']['target_classes'])
    tracker = VehicleTracker()
    transformer = PerspectiveTransformer(cfg['geometry']['src_points'], cfg['geometry']['dst_points'])
    speed_calc = SpeedCalculator(cfg['geometry']['pixels_per_meter'], cfg['logic']['moving_average_frames'])
    logger = ViolationLogger()
    
    # Open Video
    cap = cv2.VideoCapture(cfg['video']['input_path'])
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Keep track of who we've already logged to avoid spamming the CSV
    logged_violators = set()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Phase 1: Semantic Detection
        detections = detector.detect(frame, cfg['geometry']['roi_polygon'])
        
        # Phase 3: Tracking (Notice we pass the frame for the DeepSORT visual Re-ID)
        tracked_objects = tracker.update(detections, frame)
        
        current_speeds = {}
        
        # Phase 2 & 4: Geometry and Physics
        for obj in tracked_objects:
            track_id = obj['id']
            
            # Map centroid to Bird's Eye View
            bev_point = transformer.transform_point(obj['centroid'])
            
            if bev_point:
                # Calculate speed using the moving average queue
                speed = speed_calc.get_velocity(track_id, bev_point, fps)
                current_speeds[track_id] = speed
                
                # Violation Logic
                if speed > cfg['logic']['speed_limit_kmh'] and track_id not in logged_violators:
                    logger.log(track_id, speed, frame, obj['bbox'])
                    logged_violators.add(track_id)
                    print(f"VIOLATION LOGGED: ID {track_id} at {speed:.1f} km/h")
                    
        # Visualize
        output_frame = draw_frame(frame, tracked_objects, current_speeds, cfg['logic']['speed_limit_kmh'])
        
        cv2.imshow("Speed Violation System", output_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()