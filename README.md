# Biomechanical-Kinematics: Physics-Informed Edge Tracking & Disentangled Hybrid Neural Network

A real-time clinical biomechanics and squat form assessment framework designed for edge hardware (optimized for macOS / Apple Silicon `arm64`) using a monocular webcam. The system pairs a C++17 kinematics engine (`st_kinematics_cpp`) featuring a confidence-driven **Adaptive Extended Kalman Filter (A-EKF)**, $\mathbb{SE}(3)$ alignment, and **Probabilistic Dynamic Time Warping (p-DTW)** with a **Disentangled Dual-Stream Hybrid Neural Network** that separates spatial posture (**X**) from temporal movement dynamics (**Y**).

---

## Key Highlights & Benchmarks

* **Disentangled Dual-Stream Hybrid AI** (`hybrid_kinematics_net.py`):
  * **Network A (`SpatialPostureNet` — Parameter X):** Trained on $\mathbb{SE}(3)$-aligned, EKF-smoothed 3D lower-body coordinates (`0.9269` ROC-AUC, `77.78%` accuracy).
  * **Network B (`TemporalDynamicsNet` — Parameter Y):** Trained on joint velocities, accelerations, and knee flexion angles (`0.5198` ROC-AUC, `53.33%` accuracy).
  * **Hybrid Network (`HybridBiomechanicalNet` — X + Y Fused):** Combines learned representations from both streams via a fusion head, achieving **`0.9565` ROC-AUC** and **`91.11%` accuracy**.
* **C++17 Kinematics Core** (`st_kinematics.cpp`): Stateful `AdaptiveJointEKF` with visibility-scaled measurement noise, occlusion coasting, and Normalized Innovation Squared (NIS) outlier gating alongside batch EKF, $\mathbb{SE}(3)$ Procrustes alignment, and Mahalanobis p-DTW exposed via `pybind11`.
* **Live Monocular Webcam Pipeline** (`main_pipeline.py`): Real-time pose tracking with a full-leg visibility gate, 2D planar knee flexion angle debouncing for rep state transitions (`WAITING` / `UP` / `DOWN`), a rolling memory buffer, and an OpenCV clinical HUD.

---

## Repository Structure

```text
Biomechanical-Kinematics/
├── st_kinematics.cpp          # C++17 AdaptiveJointEKF & STKinematicsEngine (pybind11 + Eigen)
├── setup.py                   # Build script for compiling st_kinematics_cpp extension
├── hybrid_kinematics_net.py   # Disentangled X/Y feature extraction, dual-stream & hybrid training
├── main_pipeline.py           # Live webcam clinical biomechanics tracker & HUD overlay
├── paper_experiments.py       # Offline UI-PRMD ablation & ROC evaluation script
├── Data_Correct.csv           # Clinically correct UI-PRMD kinematic sequences
├── Data_Incorrect.csv         # Clinically incorrect/anomalous UI-PRMD kinematic sequences
├── net_spatial_X.pt           # Saved weights for SpatialPostureNet (generated after training)
├── net_temporal_Y.pt          # Saved weights for TemporalDynamicsNet (generated after training)
├── hybrid_fusion_net.pt       # Saved weights for HybridBiomechanicalNet (generated after training)
└── README.md