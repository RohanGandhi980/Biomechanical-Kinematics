import cv2
import mediapipe as mp
import numpy as np
import st_kinematics_cpp as st_cpp


class KinematicFitPipeline:

  def __init__(self):
    self.mp_pose = mp.solutions.pose
    self.pose = self.mp_pose.Pose(
        min_detection_confidence=0.6, min_tracking_confidence=0.6
    )
    self.mp_draw = mp.solutions.drawing_utils

    self.ekf_hip = st_cpp.JointEKF(dt=0.033)
    self.ekf_knee = st_cpp.JointEKF(dt=0.033)
    self.ekf_ankle = st_cpp.JointEKF(dt=0.033)

    self.user_angles_buffer = []
    self.user_covs_buffer = []

    self.ref_angles = [np.array([170.0 - (i * 8), 0.0]) for i in range(10)] + [
        np.array([90.0 + (i * 8), 0.0]) for i in range(10)
    ]

    self.rep_count = 0
    self.stage = "UP"
    self.last_score = 100.0

  def compute_robust_kinematics(self, hip, knee, ankle):
    """Computes stable 3D Flexion (0 to 180 deg) and Valgus deviation."""
    vec_thigh = hip - knee
    vec_shin = ankle - knee

    norm_thigh = np.linalg.norm(vec_thigh) + 1e-6
    norm_shin = np.linalg.norm(vec_shin) + 1e-6

    #flexion angle
    cos_angle = np.dot(vec_thigh, vec_shin) / (norm_thigh * norm_shin)
    flexion = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    #valgus angle
    cross_prod = np.cross(vec_thigh / norm_thigh, vec_shin / norm_shin)
    valgus = np.degrees(np.arcsin(np.clip(cross_prod[0], -1.0, 1.0)))

    return np.array([flexion, valgus])

  def run(self):
    cap = cv2.VideoCapture(0)

    # Thresholds calibrated for webcam squats
    SQUAT_DEPTH_THRESHOLD = 115.0  # Trigger DOWN state below 115 deg
    STAND_UP_THRESHOLD = 155.0  # Trigger UP state above 155 deg

    while cap.isOpened():
      ret, frame = cap.read()
      if not ret:
        break

      h, w, _ = frame.shape
      rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      results = self.pose.process(rgb_frame)

      if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        #tries to detect more of the leg
        left_vis = lm[23].visibility + lm[25].visibility + lm[27].visibility
        right_vis = lm[24].visibility + lm[26].visibility + lm[28].visibility

        if right_vis >= left_vis:
          h_idx, k_idx, a_idx = 24, 26, 28 
          leg_label = "RIGHT"
        else:
          h_idx, k_idx, a_idx = 23, 25, 27
          leg_label = "LEFT"
        
        #extract the raw coordinates
        raw_hip = np.array(
            [lm[h_idx].x * w, lm[h_idx].y * h, lm[h_idx].z * w]
        )
        raw_knee = np.array(
            [lm[k_idx].x * w, lm[k_idx].y * h, lm[k_idx].z * w]
        )
        raw_ankle = np.array(
            [lm[a_idx].x * w, lm[a_idx].y * h, lm[a_idx].z * w]
        )

        self.ekf_hip.predict()
        self.ekf_hip.update(raw_hip, lm[h_idx].visibility)

        self.ekf_knee.predict()
        self.ekf_knee.update(raw_knee, lm[k_idx].visibility)

        self.ekf_ankle.predict()
        self.ekf_ankle.update(raw_ankle, lm[a_idx].visibility)

        smooth_hip = self.ekf_hip.get_position()
        smooth_knee = self.ekf_knee.get_position()
        smooth_ankle = self.ekf_ankle.get_position()

        angles = self.compute_robust_kinematics(
            smooth_hip, smooth_knee, smooth_ankle
        )
        flexion, valgus = angles[0], angles[1]

        self.user_angles_buffer.append(angles)

        cov_calibrated = self.ekf_knee.get_covariance()[:2, :2] + (
            np.eye(2) * 150.0
        )
        self.user_covs_buffer.append(cov_calibrated)

        if flexion < SQUAT_DEPTH_THRESHOLD and self.stage == "UP":
          self.stage = "DOWN"
          print(f"[ACTION] Squat Depth Reached ({int(flexion)} deg)")

        if flexion > STAND_UP_THRESHOLD and self.stage == "DOWN":
          self.stage = "UP"
          self.rep_count += 1
          if len(self.user_angles_buffer) > 5:
            self.last_score = st_cpp.ProbabilisticDTW.compute_score(
                self.user_angles_buffer, self.ref_angles, self.user_covs_buffer
            )
            print(
                f"[REP COMPLETE] Reps: {self.rep_count} | p-DTW Form Score:"
                f" {self.last_score:.1f}%"
            )

          self.user_angles_buffer.clear()
          self.user_covs_buffer.clear()

        self.mp_draw.draw_landmarks(
            frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
        )
        cv2.rectangle(frame, (10, 10), (380, 160), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Active Leg: {leg_label} | State: {self.stage}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Flexion: {int(flexion)} deg (Target: <115)",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Valgus:  {int(valgus)} deg",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Reps: {self.rep_count} | Form Score: {self.last_score:.1f}%",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

      cv2.imshow("ST-KinematicsFit Hybrid Pipeline", frame)
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
  pipeline = KinematicFitPipeline()
  pipeline.run()