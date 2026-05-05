from deep_sort_realtime.deepsort_tracker import DeepSort

class VehicleTracker:
    def __init__(self, max_age=30, n_init=3):
        """
        max_age: Frames to keep a track alive without a detection (handles occlusion).
        n_init: Consecutive frames a vehicle must be detected before confirming the track.
        """
        # We use the lightweight 'mobilenet' embedder to keep FPS high
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=0.2,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True
        )

    def update(self, detections, frame):
        """
        Updates the tracker with YOLO detections and returns active tracks.
        """
        # Pass detections and the raw frame to DeepSORT to extract visual features
        tracks = self.tracker.update_tracks(detections, frame=frame)
        
        active_tracks = []
        for track in tracks:
            # Skip unconfirmed tracks (could be noise or a 1-frame glitch)
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb() # Left, Top, Right, Bottom
            
            # Calculate the centroid (Bottom-Center of the bounding box)
            x_center = int((ltrb[0] + ltrb[2]) / 2)
            y_bottom = int(ltrb[3]) 
            centroid = (x_center, y_bottom)
            
            active_tracks.append({
                'id': track_id,
                'bbox': [int(x) for x in ltrb],
                'centroid': centroid
            })
            
        return active_tracks