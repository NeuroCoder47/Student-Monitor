# engagement_pipeline.py
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from datetime import datetime

class EngagementPipeline:
    def __init__(self, history_window_seconds=5):
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5
        )
        self.history_window = history_window_seconds
        self.state_history = deque(maxlen=history_window_seconds * 10)
        self.gaze_off_screen_start = None
        self.last_gaze_direction = "center"
        
    def process_frame(self, frame):
       
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        
        face_detection = self.face_detection.process(rgb_frame)
        face_mesh_result = self.face_mesh.process(rgb_frame)
        
        face_count = len(face_detection.detections) if face_detection.detections else 0
        annotated_frame = frame.copy()
        
        if face_count == 0:
            state = 'no_face'
            gaze = 'unknown'
            self.gaze_off_screen_start = None
            cv2.putText(annotated_frame, "No Face Detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
            
        elif face_count > 1:
            state = 'multiple_faces'
            gaze = 'unknown'
            self.gaze_off_screen_start = None
            cv2.putText(annotated_frame, "Multiple Faces Detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        else:
            if not face_mesh_result.multi_face_landmarks:
                state = 'no_face'
                gaze = 'unknown'
                self.gaze_off_screen_start = None
            else:
                landmarks = face_mesh_result.multi_face_landmarks[0]
                lmk_array = np.array([(lm.x * w, lm.y * h) for lm in landmarks.landmark])
                
                gaze = self._estimate_gaze_direction(lmk_array, w, h)
                state = self._detect_confusion(lmk_array)
                
                self._draw_landmarks(annotated_frame, lmk_array)
        
        self._draw_state_label(annotated_frame, state, gaze)
        
        gaze_off_screen_duration = self._update_gaze_tracking(gaze)
        proctor_alert = gaze_off_screen_duration > 4.0 if gaze_off_screen_duration is not None else False
        
        result = {
            'state': state,
            'gaze': gaze,
            'gaze_off_screen_duration': gaze_off_screen_duration or 0.0,
            'proctor_alert': proctor_alert,
            'face_count': face_count,
            'frame_annotated': annotated_frame,
            'timestamp': datetime.now()
        }
        
        self.state_history.append(result)
        return result
    
    def _estimate_gaze_direction(self, landmarks, w, h):
    
        left_eye_indices = [33, 160, 158, 133, 153, 144]
        right_eye_indices = [362, 385, 387, 263, 373, 380]
        
        left_eye = landmarks[left_eye_indices]
        right_eye = landmarks[right_eye_indices]
        
        left_center = left_eye.mean(axis=0)
        right_center = right_eye.mean(axis=0)
        
        left_min_x = left_eye[:, 0].min()
        left_max_x = left_eye[:, 0].max()
        right_min_x = right_eye[:, 0].min()
        right_max_x = right_eye[:, 0].max()
        
        left_h_ratio = (left_center[0] - left_min_x) / (left_max_x - left_min_x) if (left_max_x - left_min_x) > 0 else 0.5
        right_h_ratio = (right_center[0] - right_min_x) / (right_max_x - right_min_x) if (right_max_x - right_min_x) > 0 else 0.5
        
        h_ratio = (left_h_ratio + right_h_ratio) / 2
        
        if h_ratio < 0.35:
            return 'left'
        elif h_ratio > 0.65:
            return 'right'
        else:
            return 'center'
    
    def _detect_confusion(self, landmarks):
       
        nose = landmarks[1]
        left_eyebrow = landmarks[105]
        right_eyebrow = landmarks[334]
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        mouth_top = landmarks[13]
        mouth_bottom = landmarks[14]
        
        left_eye = landmarks[33:38]
        right_eye = landmarks[362:367]
        
        eyebrow_raise = (left_eyebrow[1] + right_eyebrow[1]) / 2 - nose[1]
        eyebrow_raised = eyebrow_raise < -0.08
        
        mouth_height = abs(mouth_top[1] - mouth_bottom[1])
        mouth_width = abs(mouth_right[0] - mouth_left[0])
        mouth_open = mouth_height > mouth_width * 0.15
        
        head_tilt = abs(left_eye.mean(axis=0)[1] - right_eye.mean(axis=0)[1]) / max(
            abs(left_eye.mean(axis=0)[0] - right_eye.mean(axis=0)[0]), 1
        )
        tilted = head_tilt > 0.15
        
        eye_aspect_ratio = self._compute_eye_aspect_ratio(landmarks)
        eyes_narrow = eye_aspect_ratio < 0.2
        
        confusion_score = (
            int(eyebrow_raised) * 0.3 +
            int(tilted) * 0.3 +
            int(eyes_narrow) * 0.25 +
            int(not mouth_open) * 0.15
        )
        
        if confusion_score > 0.6:
            return 'confused'
        elif mouth_open and not eyebrow_raised:
            return 'happy'
        else:
            return 'focused'
    
    def _compute_eye_aspect_ratio(self, landmarks):
       
        left_eye = landmarks[33:38]
        right_eye = landmarks[362:367]
        
        def aspect_ratio(eye_points):
            vertical = np.linalg.norm(eye_points[1] - eye_points[4])
            horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
            return vertical / horizontal if horizontal > 0 else 0.3
        
        left_ar = aspect_ratio(left_eye)
        right_ar = aspect_ratio(right_eye)
        return (left_ar + right_ar) / 2
    
    def _update_gaze_tracking(self, current_gaze):
        
        off_screen = current_gaze in ['left', 'right', 'up', 'down']
        
        if off_screen:
            if self.gaze_off_screen_start is None:
                self.gaze_off_screen_start = datetime.now()
            duration = (datetime.now() - self.gaze_off_screen_start).total_seconds()
            return duration
        else:
            self.gaze_off_screen_start = None
            return 0.0
    
    def _draw_landmarks(self, frame, landmarks, draw_indices=None):
       
        if draw_indices is None:
            draw_indices = [33, 46, 70, 63, 105, 107, 334, 336, 362, 375, 61, 291, 13, 14]
        
        for idx in draw_indices:
            if idx < len(landmarks):
                x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    
    def _draw_state_label(self, frame, state, gaze):
        
        colors = {
            'focused': (0, 255, 0),
            'happy': (0, 255, 255),
            'confused': (0, 165, 255),
            'no_face': (128, 128, 128),
            'multiple_faces': (0, 0, 255),
            'unknown': (128, 128, 128)
        }
        color = colors.get(state, (255, 255, 255))
        cv2.putText(frame, f"State: {state.upper()}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Gaze: {gaze.upper()}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    
    def get_state_history(self):
        
        return list(self.state_history)
    
    def reset_session(self):
       
        self.state_history.clear()
        self.gaze_off_screen_start = None
