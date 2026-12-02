// st_kinematics.cpp
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <vector>
#include <cmath>
#include <algorithm>

namespace py = pybind11;
using namespace Eigen;

// ============================================================================
// 1. STATEFUL CONFIDENCE-DRIVEN ADAPTIVE EKF (For Live Webcam Tracking)
// ============================================================================
class AdaptiveJointEKF {
private:
    VectorXd x;      // State: [x, y, z, vx, vy, vz, ax, ay, az]^T
    MatrixXd P;      // Error covariance (9x9)
    MatrixXd F;      // State transition matrix (9x9)
    MatrixXd H;      // Measurement matrix (3x9)
    MatrixXd Q;      // Process noise covariance (9x9)
    double base_r;   // Base measurement noise variance
    double conf_thresh;
    bool initialized;

public:
    AdaptiveJointEKF(double dt = 0.033, double process_noise = 0.05, 
                     double measurement_noise = 0.5, double confidence_threshold = 0.4)
        : base_r(measurement_noise), conf_thresh(confidence_threshold), initialized(false) {
        
        x = VectorXd::Zero(9);
        P = MatrixXd::Identity(9, 9) * 1.0;

        // Constant Acceleration Kinematic Model
        F = MatrixXd::Identity(9, 9);
        F.block(0, 3, 3, 3) = MatrixXd::Identity(3, 3) * dt;
        F.block(3, 6, 3, 3) = MatrixXd::Identity(3, 3) * dt;
        F.block(0, 6, 3, 3) = MatrixXd::Identity(3, 3) * (0.5 * dt * dt);

        H = MatrixXd::Zero(3, 9);
        H.block(0, 0, 3, 3) = MatrixXd::Identity(3, 3);

        Q = MatrixXd::Identity(9, 9) * process_noise;
    }

    void predict() {
        if (!initialized) return;
        x = F * x;
        P = F * P * F.transpose() + Q;
    }

    void update(const Vector3d& z, double confidence) {
        if (!initialized) {
            x.head(3) = z;
            initialized = true;
            return;
        }

        // Occlusion Handling: If confidence drops below threshold, ignore camera
        // and coast on internal kinematic prediction (R_k -> infinity)
        if (confidence < conf_thresh) {
            return;
        }

        // Confidence-scaled measurement noise
        double eps = 1e-3;
        double adaptive_r = base_r / std::max(confidence, eps);
        Matrix3d R = Matrix3d::Identity() * adaptive_r;

        // Compute Innovation (Residual)
        Vector3d y = z - H * x;
        Matrix3d S = H * P * H.transpose() + R;
        Matrix3d S_inv = S.inverse();

        // Innovation Gating (NIS) to reject sudden webcam glitches / joint swaps
        double nis = y.transpose() * S_inv * y;
        if (nis > 16.0) { // Chi-square 3-DOF outlier threshold
            R *= (nis / 4.0);
            S = H * P * H.transpose() + R;
            S_inv = S.inverse();
        }

        // Kalman Gain & State Update (Joseph form for numerical stability)
        MatrixXd K = P * H.transpose() * S_inv;
        x = x + K * y;
        MatrixXd I_KH = MatrixXd::Identity(9, 9) - K * H;
        P = I_KH * P * I_KH.transpose() + K * R * K.transpose();
    }

    Vector3d get_position() const { return x.head(3); }
    Vector3d get_velocity() const { return x.segment(3, 3); }
    Vector3d get_acceleration() const { return x.tail(3); }
    MatrixXd get_covariance() const { return P.block(0, 0, 3, 3); }
};

// ============================================================================
// 2. BATCH ENGINE (For Offline Paper Experiments & SE(3) / p-DTW)
// ============================================================================
class STKinematicsEngine {
public:
    static MatrixXd apply_ekf(const MatrixXd& noisy_trajectory, double dt) {
        int n_frames = noisy_trajectory.rows();
        MatrixXd smoothed = MatrixXd::Zero(n_frames, 3);
        AdaptiveJointEKF ekf(dt, 0.01, 0.1, 0.1);

        for (int i = 0; i < n_frames; ++i) {
            Vector3d z = noisy_trajectory.row(i).transpose();
            // Treat zeroed-out occlusion frames as 0.0 confidence
            double conf = (z.norm() < 1e-6) ? 0.0 : 1.0;
            ekf.predict();
            ekf.update(z, conf);
            smoothed.row(i) = ekf.get_position().transpose();
        }
        return smoothed;
    }

    static MatrixXd align_se3(const MatrixXd& source, const MatrixXd& target) {
        Vector3d centroid_src = source.colwise().mean();
        Vector3d centroid_tgt = target.colwise().mean();

        MatrixXd centered_src = source.rowwise() - centroid_src.transpose();
        MatrixXd centered_tgt = target.rowwise() - centroid_tgt.transpose();

        MatrixXd covariance = centered_src.transpose() * centered_tgt;
        JacobiSVD<MatrixXd> svd(covariance, ComputeFullU | ComputeFullV);

        MatrixXd R = svd.matrixV() * svd.matrixU().transpose();
        if (R.determinant() < 0) {
            MatrixXd V = svd.matrixV();
            V.col(2) *= -1;
            R = V * svd.matrixU().transpose();
        }

        Vector3d t = centroid_tgt - R * centroid_src;
        return (R * source.transpose()).transpose().rowwise() + t.transpose();
    }

    static double compute_pdtw(const MatrixXd& seq1, const MatrixXd& seq2, double variance_prior) {
        int n = seq1.rows();
        int m = seq2.rows();
        MatrixXd dtw = MatrixXd::Constant(n + 1, m + 1, std::numeric_limits<double>::infinity());
        dtw(0, 0) = 0.0;

        MatrixXd inv_cov = (MatrixXd::Identity(seq1.cols(), seq1.cols()) * variance_prior).inverse();

        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= m; ++j) {
                VectorXd diff = seq1.row(i - 1) - seq2.row(j - 1);
                double cost = std::sqrt(diff.transpose() * inv_cov * diff);
                dtw(i, j) = cost + std::min({dtw(i - 1, j), dtw(i, j - 1), dtw(i - 1, j - 1)});
            }
        }
        return dtw(n, m) / (n + m);
    }
};

PYBIND11_MODULE(st_kinematics_cpp, m) {
    m.doc() = "ST-Kinematics C++ Engine with Adaptive Joint EKF";

    py::class_<AdaptiveJointEKF>(m, "AdaptiveJointEKF")
        .def(py::init<double, double, double, double>(),
             py::arg("dt") = 0.033, py::arg("process_noise") = 0.05,
             py::arg("measurement_noise") = 0.5, py::arg("confidence_threshold") = 0.4)
        .def("predict", &AdaptiveJointEKF::predict)
        .def("update", &AdaptiveJointEKF::update)
        .def("get_position", &AdaptiveJointEKF::get_position)
        .def("get_velocity", &AdaptiveJointEKF::get_velocity)
        .def("get_acceleration", &AdaptiveJointEKF::get_acceleration)
        .def("get_covariance", &AdaptiveJointEKF::get_covariance);

    py::class_<STKinematicsEngine>(m, "STKinematicsEngine")
        .def_static("apply_ekf", &STKinematicsEngine::apply_ekf)
        .def_static("align_se3", &STKinematicsEngine::align_se3)
        .def_static("compute_pdtw", &STKinematicsEngine::compute_pdtw);
}