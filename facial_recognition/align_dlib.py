"""
Face detection and alignment using Dlib's 68-point shape predictor.
Aligns faces based on inner eye corners and bottom lip position.
"""

import cv2
import numpy as np

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False


INNER_EYES_AND_BOTTOM_LIP = [39, 42, 57]
OUTER_EYES_AND_NOSE = [36, 45, 33]

MINSIZE = 20
THRESHOLD = [0.6, 0.7, 0.7]
FACTOR = 0.709
IMAGE_SIZE = 160
MARGIN = 32


class AlignDlib:
    def __init__(self, predictor_path):
        if not DLIB_AVAILABLE:
            raise RuntimeError(
                "dlib is not installed. Run: pip install dlib"
            )
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

    def get_all_face_bounding_boxes(self, rgb_img):
        """Return bounding boxes for all faces detected in the image."""
        assert rgb_img is not None
        try:
            return self.detector(rgb_img, 1)
        except Exception as e:
            print(f"Warning: face detection failed: {e}")
            return []

    def get_largest_face_bounding_box(self, rgb_img, skip_multi=False):
        """Return the bounding box of the largest face in the image."""
        assert rgb_img is not None
        faces = self.get_all_face_bounding_boxes(rgb_img)
        if not faces:
            return None
        if skip_multi and len(faces) > 1:
            return None
        return max(faces, key=lambda rect: rect.width() * rect.height())

    def find_landmarks(self, rgb_img, bb):
        """Find the 68 facial landmarks given a bounding box."""
        assert bb is not None
        return self.predictor(rgb_img, bb)

    def align(self, size, rgb_img, bb=None, landmarks=None,
              landmark_indices=INNER_EYES_AND_BOTTOM_LIP,
              skip_multi=False, scale=1.0):
        """
        Align and crop a face from rgb_img.

        Args:
            size: Output image size (square).
            rgb_img: Input image in RGB format.
            bb: Bounding box (detected if None).
            landmarks: Pre-computed landmarks (detected if None).
            landmark_indices: Which landmarks to use for alignment.
            skip_multi: Skip images with multiple faces.
            scale: Scale factor for crop area.

        Returns:
            Aligned and cropped face as numpy array, or None if not found.
        """
        assert rgb_img is not None
        assert size > 0

        if bb is None:
            bb = self.get_largest_face_bounding_box(rgb_img, skip_multi)
        if bb is None:
            return None

        if landmarks is None:
            landmarks = self.find_landmarks(rgb_img, bb)

        landmark_coords = list(map(
            lambda i: (landmarks.part(i).x, landmarks.part(i).y),
            landmark_indices
        ))

        # Template points for the target alignment
        if landmark_indices == INNER_EYES_AND_BOTTOM_LIP:
            np_landmark_indices = [
                [0.0, 0.339],
                [1.0, 0.339],
                [0.5, 0.733]
            ]
        else:
            np_landmark_indices = [
                [0.0, 0.4],
                [1.0, 0.4],
                [0.5, 0.6]
            ]

        H = cv2.getAffineTransform(
            np.float32(landmark_coords),
            np.float32(np.array(np_landmark_indices) * size)
        )
        thumbnail = cv2.warpAffine(rgb_img, H, (size, size))
        return thumbnail