import cv2
import numpy as np

class PerspectiveTransformer:
    def __init__(self, src_points, dst_points):
        """
        Calculates the Homography Matrix from your calibration points.
        """
        self.src = np.array(src_points, dtype=np.float32)
        self.dst = np.array(dst_points, dtype=np.float32)
        
        # Calculate the 3x3 Homography Matrix (H)
        self.H, _ = cv2.findHomography(self.src, self.dst)

    def transform_point(self, point):
        """
        Transforms a (x, y) centroid from the camera view to the BEV.
        """
        # Format the point as a homogeneous coordinate [x, y, 1]
        p = np.array([[point[0]], [point[1]], [1.0]])
        
        # Matrix multiplication: H * p
        transformed_p = self.H.dot(p)
        
        # Normalize by the homogeneous coordinate (w') to get cartesian x,y
        if transformed_p[2][0] != 0:
            x_prime = transformed_p[0][0] / transformed_p[2][0]
            y_prime = transformed_p[1][0] / transformed_p[2][0]
            return (x_prime, y_prime)
        
        return None