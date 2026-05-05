import cv2
import yaml

# Load your video
with open("config/settings.yaml", "r") as f:
    cfg = yaml.safe_load(f)
    
cap = cv2.VideoCapture(cfg['video']['input_path'])
ret, frame = cap.read()

def click_event(event, x, y, flags, params):
    # If you left-click the mouse, it prints the X, Y coordinates to the terminal
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"[{x}, {y}],")
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow("Calibration - Click 4 points!", frame)

if ret:
    cv2.imshow("Calibration - Click 4 points!", frame)
    cv2.setMouseCallback("Calibration - Click 4 points!", click_event)
    print("Click on the video to get coordinates. Press any key to close.")
    cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()