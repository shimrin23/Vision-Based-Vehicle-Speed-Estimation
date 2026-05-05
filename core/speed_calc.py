import numpy as np
from collections import deque

class SpeedCalculator:
    def __init__(self, ppm, max_frames=5):
        """
        ppm: Pixels-Per-Meter ratio to convert pixel distance to real-world meters.
        max_frames: The sliding window size for the moving average filter.
        """
        self.ppm = ppm
        self.max_frames = max_frames
        # Dictionary to store the history of BEV points for each tracked ID
        self.track_history = {}

    def get_velocity(self, track_id, current_bev, fps):
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.max_frames)
        
        self.track_history[track_id].append(current_bev)
        
        # We need the queue to fill up before calculating a stable speed
        if len(self.track_history[track_id]) < self.max_frames:
            return 0.0
            
        # Calculate distance between the oldest and newest point in our rolling window
        oldest_bev = self.track_history[track_id][0]
        newest_bev = self.track_history[track_id][-1]
        
        pixel_distance = np.linalg.norm(np.array(newest_bev) - np.array(oldest_bev))
        meter_distance = pixel_distance / self.ppm
        
        # Time = Frames elapsed / Frames Per Second
        time_elapsed = (len(self.track_history[track_id]) - 1) / fps
        
        if time_elapsed == 0:
            return 0.0
            
        speed_mps = meter_distance / time_elapsed
        speed_kmh = speed_mps * 3.6
        
        return speed_kmh