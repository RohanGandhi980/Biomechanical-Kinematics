// ==========================================
// FILE: advanced_math_core.cpp
// PURPOSE: High-Speed Linear Algebra & Probability Engine
// ==========================================

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <cmath>
#include <algorithm>
#include <vector>

namespace py = pybind11;

// =====================================================================
// 1. EXTENDED KALMAN FILTER (EKF)
// How it helps the paper: Stops the skeleton from twitching when the webcam lags.
// =====================================================================
class JointEKF {
private:
    // x_: The State. 9 numbers representing [Position X,Y,Z | Velocity X,Y,Z | Acceleration X,Y,Z]
    Eigen::VectorXd x_; 
    
    // P_: The Covariance or "Bubble of Doubt". A 9x9 grid. Big numbers = we are unsure where the joint is.
    Eigen::MatrixXd P_; 
    
    // F_: The Physics Model. Predicts where the joint will go based on its current speed.
    Eigen::MatrixXd F_; 
    
    // H_: The Lens. Maps our complex 9D physics state down to the simple 3D (X,Y,Z) the camera sees.
    Eigen::MatrixXd H_; 
    
    // Q_: Process Noise. Accounts for human randomness (e.g., a sudden twitch that physics didn't predict).
    Eigen::MatrixXd Q_; 

public:
    // dt: Delta time (0.033 seconds, which is 1 frame of a 30 FPS camera)
    JointEKF(double dt = 0.033) {
        x_ = Eigen::VectorXd::Zero(9);
        P_ = Eigen::MatrixXd::Identity(9, 9) * 0.1; 

        F_ = Eigen::MatrixXd::Identity(9, 9);
        // Physics Rule 1: New Position = Old Position + (Velocity * Time)
        F_.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
        // Physics Rule 2: New Position = Old Position + 0.5 * (Acceleration * Time^2)
        F_.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * (0.5 * dt * dt);
        // Physics Rule 3: New Velocity = Old Velocity + (Acceleration * Time)
        F_.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;

        H_ = Eigen::MatrixXd::Zero(3, 9);
        H_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();

        Q_ = Eigen::MatrixXd::Identity(9, 9) * 0.05;
    }

    // Step 1: Guess where the joint is before looking at the camera.
    void predict() {
        x_ = F_ * x_; 
        P_ = F_ * P_ * F_.transpose() + Q_; // Uncertainty grows slightly as time passes
    }

    // Step 2: Correct the guess using the camera.
    // z = Raw X,Y,Z from camera. confidence = How sure the AI is (0.0 to 1.0)
    void update(const Eigen::Vector3d& z, double confidence) {
        // R is the Camera's Doubt. If confidence is low, R gets huge.
        double measurement_variance = (1.0 - std::clamp(confidence, 0.01, 1.0)) * 10.0;
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * measurement_variance;

        // Kalman Gain (K): The golden ratio. If the camera is blurry (R is big), K becomes tiny, 
        // meaning we ignore the camera and trust our physics prediction instead.
        Eigen::MatrixXd S = H_ * P_ * H_.transpose() + R;
        Eigen::MatrixXd K = P_ * H_.transpose() * S.inverse();

        // Fix our guess based on the golden ratio
        Eigen::Vector3d error = z - (H_ * x_); 
        x_ = x_ + (K * error);
        
        // Shrink our Bubble of Doubt because we just got new information
        P_ = (Eigen::MatrixXd::Identity(9, 9) - K * H_) * P_;
    }

    Eigen::Vector3d get_position() const { return x_.segment<3>(0); }
    Eigen::Matrix3d get_covariance() const { return P_.block<3, 3>(0, 0); }
};

// =====================================================================
// 2. SE(3) PROCRUSTES ALIGNMENT
// How it helps the paper: Standardizes user height. Fixes the "Squished Skeleton" flaw in older papers.
// =====================================================================
class ProcrustesAligner {
public:
    // source: User's 33 points. target: Perfect professional's 33 points.
    static Eigen::MatrixXd align_se3(const Eigen::MatrixXd& source, const Eigen::MatrixXd& target) {
        
        // 1. Find the belly buttons (centroids) of both skeletons
        Eigen::RowVector3d center_src = source.colwise().mean();
        Eigen::RowVector3d center_tgt = target.colwise().mean();
        
        // 2. Move both skeletons so their belly buttons are perfectly at coordinate (0,0,0)
        Eigen::MatrixXd X = source.rowwise() - center_src;
        Eigen::MatrixXd Y = target.rowwise() - center_tgt;

        // 3. Cross-Covariance Matrix (H): A grid measuring how twisted the user is compared to the pro.
        Eigen::Matrix3d H = X.transpose() * Y;

        // 4. SVD (Singular Value Decomposition): The math tool that untangles H into a pure, clean Rotation (R).
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose(); 

        // Math safety check: Prevents the math from flipping the skeleton inside-out like a glove.
        if (R.determinant() < 0) {
            Eigen::Matrix3d V = svd.matrixV();
            V.col(2) *= -1.0;
            R = V * svd.matrixU().transpose();
        }

        // 5. Scale (s): Calculate exactly how much to zoom in/out to match the professional's height.
        double s = svd.singularValues().sum() / X.squaredNorm();

        // 6. Apply the perfect Zoom (s), Spin (R), and put the skeleton back on the floor (center_tgt).
        return (s * X * R).rowwise() + center_tgt;
    }
};

// =====================================================================
// 3. PROBABILISTIC DTW (p-DTW)
// How it helps the paper: Computes a fair 0-100 Form Score regardless of rep speed.
// =====================================================================
class ProbabilisticDTW {
public:
    static double compute_score(const std::vector<Eigen::VectorXd>& user_seq,
                                const std::vector<Eigen::VectorXd>& ref_seq,
                                const std::vector<Eigen::MatrixXd>& user_covs) {
        
        int N = user_seq.size(); // Frames in user's rep
        int M = ref_seq.size();  // Frames in professional's rep
        if (N == 0 || M == 0) return 0.0;

        // dp: A 2D grid that maps User Time against Professional Time.
        std::vector<std::vector<double>> dp(N + 1, std::vector<double>(M + 1, 1e9));
        dp[0][0] = 0.0;

        for (int i = 1; i <= N; ++i) {
            for (int j = 1; j <= M; ++j) {
                Eigen::VectorXd diff = user_seq[i - 1] - ref_seq[j - 1];
                
                // MAHALANOBIS DISTANCE: (Difference) divided by (Uncertainty).
                // If the Kalman Filter said the camera was blurry (high user_covs), 
                // this math shrinks the difference so the user doesn't lose points unfairly.
                Eigen::MatrixXd cov_inv = user_covs[i - 1].inverse();
                double mahalanobis_sq = diff.transpose() * cov_inv * diff;
                double cost = std::sqrt(mahalanobis_sq);

                // Find the cheapest path through the grid (handles fast and slow reps perfectly)
                double min_prev = std::min({ dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] });
                dp[i][j] = cost + min_prev;
            }
        }

        // Convert the final raw penalty cost into a strict 0-100% Form Score.
        // 0.05 is the harshness multiplier.
        double normalized_cost = dp[N][M] / std::sqrt(N * N + M * M);
        double form_score = 100.0 * std::exp(-0.05 * normalized_cost);
        return std::clamp(form_score, 0.0, 100.0);
    }
};

// =====================================================================
// PYBIND11 BINDINGS (The Translator)
// This code tells Python exactly what C++ tools it is allowed to use.
// =====================================================================
PYBIND11_MODULE(st_kinematics_cpp, m) {
    py::class_<JointEKF>(m, "JointEKF")
        .def(py::init<double>(), py::arg("dt") = 0.033)
        .def("predict", &JointEKF::predict)
        .def("update", &JointEKF::update)
        .def("get_position", &JointEKF::get_position)
        .def("get_covariance", &JointEKF::get_covariance);

    py::class_<ProcrustesAligner>(m, "ProcrustesAligner")
        .def_static("align_se3", &ProcrustesAligner::align_se3);

    py::class_<ProbabilisticDTW>(m, "ProbabilisticDTW")
        .def_static("compute_score", &ProbabilisticDTW::compute_score);
}