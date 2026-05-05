import cv2

def draw_frame(frame, tracked_objects, speeds, speed_limit):
    for obj in tracked_objects:
        track_id = obj['id']
        x1, y1, x2, y2 = obj['bbox']
        speed = speeds.get(track_id, 0.0)
        
        # Color red if speeding, green if safe
        color = (0, 0, 255) if speed > speed_limit else (0, 255, 0)
        
        # Draw Bounding Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw ID and Speed
        label = f"ID: {track_id} | {speed:.1f} km/h"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
    return frame