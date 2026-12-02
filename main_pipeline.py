# main_pipeline.py
import cv2
import mediapipe as mp
import numpy as np
import torch
from collections import deque
import st_kinematics_cpp as st_cpp
from hybrid_kinematics_net import SpatialPostureNet, TemporalDynamicsNet, HybridBiomechanicalNet

class ClinicalBiomechanicsTracker:
    def __init__(self, weights_path="hybrid_fusion_net.pt"):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)
        self.mp_draw = mp.solutions.drawing_utils

        # Custom C++ Adaptive Kalman Filters
        self.ekf_hip = st_cpp.AdaptiveJointEKF(dt=0.033)
        self.ekf_knee = st_cpp.AdaptiveJointEKF(dt=0.033)
        self.ekf_ankle = st_cpp.AdaptiveJointEKF(dt=0.033)

        # Rolling memory (90 frames = ~3 seconds)
        self.rolling_spatial_X = deque(maxlen=90)
        self.rolling_temporal_Y = deque(maxlen=90)

        # Load Hybrid Neural Network
        self.hybrid_net = HybridBiomechanicalNet(SpatialPostureNet(), TemporalDynamicsNet())
        try:
            self.hybrid_net.load_state_dict(torch.load(weights_path, weights_only=True))
            self.hybrid_net.eval()
            self.nn_ready = True
            print("[AI] Hybrid Neural Network weights loaded.")
        except FileNotFoundError:
            self.nn_ready = False
            print("[WARNING] Run hybrid_kinematics_net.py first to generate weights.")

        # Proper State Machine variables
        self.rep_count = 0
        self.stage = "WAITING"  # WAITING -> READY (UP) -> DOWN -> UP (+1 Rep)
        self.down_frames = 0
        self.up_frames = 0
        self.clinical_score = 100.0

    def compute_planar_knee_angle(self, hip, knee, ankle):
        """Uses clean 2D (x, y) coordinates so pseudo-depth z noise doesn't skew rep counting."""
        v_thigh = hip[:2] - knee[:2]
        v_shin = ankle[:2] - knee[:2]
        cos_ang = np.dot(v_thigh, v_shin) / (np.linalg.norm(v_thigh) * np.linalg.norm(v_shin) + 1e-6)
        return np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))

    def evaluate_hybrid_rep(self):
        if not self.nn_ready or len(self.rolling_spatial_X) < 15:
            return 100.0
        X_tensor = torch.tensor(np.array(self.rolling_spatial_X), dtype=torch.float32).unsqueeze(0)
        Y_tensor = torch.tensor(np.array(self.rolling_temporal_Y), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            prob = torch.sigmoid(self.hybrid_net(X_tensor, Y_tensor)).item()
        return prob * 100.0

    def run(self):
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            results = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            status_msg = "STEP BACK: Full leg not visible"
            flexion = 0.0

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                left_vis = min(lm[23].visibility, lm[25].visibility, lm[27].visibility)
                right_vis = min(lm[24].visibility, lm[26].visibility, lm[28].visibility)

                if right_vis >= left_vis:
                    h_i, k_i, a_i = 24, 26, 28
                    min_vis = right_vis
                else:
                    h_i, k_i, a_i = 23, 25, 27
                    min_vis = left_vis

                # VISIBILITY GATE: Only run tracker if hip, knee, and ankle are clearly in frame
                if min_vis >= 0.5:
                    for ekf, idx in [(self.ekf_hip, h_i), (self.ekf_knee, k_i), (self.ekf_ankle, a_i)]:
                        raw_pt = np.array([lm[idx].x * w, lm[idx].y * h, lm[idx].z * w])
                        ekf.predict()
                        ekf.update(raw_pt, lm[idx].visibility)

                    s_hip, s_knee, s_ankle = self.ekf_hip.get_position(), self.ekf_knee.get_position(), self.ekf_ankle.get_position()
                    v_hip, v_knee, v_ankle = self.ekf_hip.get_velocity(), self.ekf_knee.get_velocity(), self.ekf_ankle.get_velocity()
                    a_hip, a_knee, a_ankle = self.ekf_hip.get_acceleration(), self.ekf_knee.get_acceleration(), self.ekf_ankle.get_acceleration()

                    flexion = self.compute_planar_knee_angle(s_hip, s_knee, s_ankle)

                    # Store disentangled X (Spatial) and Y (Temporal) streams
                    x_frame = np.concatenate([np.zeros(3), s_knee - s_hip, s_ankle - s_hip])
                    y_frame = np.concatenate([v_hip, v_knee, v_ankle, a_hip, a_knee, a_ankle, [flexion]])
                    self.rolling_spatial_X.append(x_frame)
                    self.rolling_temporal_Y.append(y_frame)

                    # PROPER DEBOUNCED SQUAT STATE MACHINE
                    if self.stage == "WAITING":
                        status_msg = "Stand straight to start"
                        if flexion > 150.0:
                            self.stage = "UP"
                    elif self.stage == "UP":
                        status_msg = "Squat down (< 110 deg)"
                        if flexion < 110.0:
                            self.down_frames += 1
                            if self.down_frames >= 3:
                                self.stage = "DOWN"
                                self.down_frames = 0
                        else:
                            self.down_frames = 0
                    elif self.stage == "DOWN":
                        status_msg = "Stand back up (> 160 deg)"
                        if flexion > 160.0:
                            self.up_frames += 1
                            if self.up_frames >= 3:
                                self.stage = "UP"
                                self.up_frames = 0
                                self.rep_count += 1
                                self.clinical_score = self.evaluate_hybrid_rep()
                                self.rolling_spatial_X.clear()
                                self.rolling_temporal_Y.clear()
                        else:
                            self.up_frames = 0

                self.mp_draw.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)

            # HUD Overlay
            cv2.rectangle(frame, (10, 10), (450, 155), (0, 0, 0), -1)
            cv2.putText(frame, f"Status: {status_msg}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(frame, f"State: {self.stage} | Knee Angle: {int(flexion)} deg", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"Squat Reps: {self.rep_count} | Hybrid Score: {self.clinical_score:.1f}%", (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Clinical Biomechanics - Hybrid AI + C++ A-EKF", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    ClinicalBiomechanicsTracker().run()