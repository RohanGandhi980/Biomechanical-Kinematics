// st_kinematics.cpp
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <vector>
#include <cmath>

namespace py = pybind11;
using namespace Eigen;

class STKinematicsEngine {
public:
    // 1. Continuous-Discrete Extended Kalman Filter (CD-EKF)
    // State: [x, y, z, vx, vy, vz, ax, ay, az]^T
    static MatrixXd apply_ekf(const MatrixXd& noisy_trajectory, double dt) {
        int n_frames = noisy_trajectory.rows();
        MatrixXd smoothed = MatrixXd::Zero(n_frames, 3);
        
        VectorXd x = VectorXd::Zero(9);
        x.head(3) = noisy_trajectory.row(0).transpose();
        
        MatrixXd P = MatrixXd::Identity(9, 9) * 1.0;
        MatrixXd F = MatrixXd::Identity(9, 9);
        F.block(0, 3, 3, 3) = MatrixXd::Identity(3, 3) * dt;
        F.block(3, 6, 3, 3) = MatrixXd::Identity(3, 3) * dt;
        F.block(0, 6, 3, 3) = MatrixXd::Identity(3, 3) * (0.5 * dt * dt);
        
        MatrixXd H = MatrixXd::Zero(3, 9);
        H.block(0, 0, 3, 3) = MatrixXd::Identity(3, 3);
        
        MatrixXd Q = MatrixXd::Identity(9, 9) * 0.01;
        MatrixXd R = MatrixXd::Identity(3, 3) * 0.1;

        for (int i = 0; i < n_frames; ++i) {
            // Predict
            x = F * x;
            P = F * P * F.transpose() + Q;
            
            // Update
            VectorXd z = noisy_trajectory.row(i).transpose();
            VectorXd y = z - H * x;
            MatrixXd S = H * P * H.transpose() + R;
            MatrixXd K = P * H.transpose() * S.inverse();
            
            x = x + K * y;
            P = (MatrixXd::Identity(9, 9) - K * H) * P;
            
            smoothed.row(i) = x.head(3).transpose();
        }
        return smoothed;
    }

    // 2. SE(3) Procrustes Alignment (Kabsch Algorithm)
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

    // 3. Mahalanobis p-DTW 
    static double compute_pdtw(const MatrixXd& seq1, const MatrixXd& seq2, double variance_prior) {
        int n = seq1.rows();
        int m = seq2.rows();
        MatrixXd dtw = MatrixXd::Constant(n + 1, m + 1, std::numeric_limits<double>::infinity());
        dtw(0, 0) = 0;

        MatrixXd inv_cov = (MatrixXd::Identity(seq1.cols(), seq1.cols()) * variance_prior).inverse();

        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= m; ++j) {
                VectorXd diff = seq1.row(i - 1) - seq2.row(j - 1);
                // Mahalanobis Distance: d = sqrt((x-y)^T * Sigma^-1 * (x-y))
                double cost = std::sqrt(diff.transpose() * inv_cov * diff);
                dtw(i, j) = cost + std::min({dtw(i - 1, j), dtw(i, j - 1), dtw(i - 1, j - 1)});
            }
        }
        return dtw(n, m) / (n + m); // Normalized score
    }
};

PYBIND11_MODULE(st_kinematics_cpp, m) {
    m.doc() = "ST-Kinematics C++ Engine for IEEE Research";
    py::class_<STKinematicsEngine>(m, "STKinematicsEngine")
        .def_static("apply_ekf", &STKinematicsEngine::apply_ekf)
        .def_static("align_se3", &STKinematicsEngine::align_se3)
        .def_static("compute_pdtw", &STKinematicsEngine::compute_pdtw);
}