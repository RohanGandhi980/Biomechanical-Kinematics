#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <cmath>
#include <algorithm>
#include <vector>

namespace py = pybind11;

// kalman filter
// helps to capture camera lag and ignore it
class JointEKF {
private:
    // represents 9 vectors of position, velocity and acceleration
    Eigen::VectorXd x_; 
    
    //creates a 9x9 grid adjusting for tall/short people
    Eigen::MatrixXd P_; 
    
    //physics model predicting the next position of the body
    Eigen::MatrixXd F_; 
    
    // maps down our 9D model to 3D model
    Eigen::MatrixXd H_; 
    
    // processes noise and accounts for random human movements
    Eigen::MatrixXd Q_; 

public:
    JointEKF(double dt = 0.033) {
        x_ = Eigen::VectorXd::Zero(9);
        P_ = Eigen::MatrixXd::Identity(9, 9) * 0.1; 

        F_ = Eigen::MatrixXd::Identity(9, 9);
        //New Position = Old Position + (Velocity * Time)
        F_.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
        //New Position = Old Position + 0.5 * (Acceleration * Time^2)
        F_.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * (0.5 * dt * dt);
        //New Velocity = Old Velocity + (Acceleration * Time)
        F_.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;

        H_ = Eigen::MatrixXd::Zero(3, 9);
        H_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();

        Q_ = Eigen::MatrixXd::Identity(9, 9) * 0.05;
    }

    //guessing where the joint is before the camera begins
    void predict() {
        x_ = F_ * x_; 
        P_ = F_ * P_ * F_.transpose() + Q_; // Uncertainty grows slightly as time passes
    }

    // correct the guss using the camera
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

// standardize the human height and fixes the squishing of the human body into a flat scale
class ProcrustesAligner {
public:
    static Eigen::MatrixXd align_se3(const Eigen::MatrixXd& source, const Eigen::MatrixXd& target) {
        
        Eigen::RowVector3d center_src = source.colwise().mean();
        Eigen::RowVector3d center_tgt = target.colwise().mean();
       
        Eigen::MatrixXd X = source.rowwise() - center_src;
        Eigen::MatrixXd Y = target.rowwise() - center_tgt;

        Eigen::Matrix3d H = X.transpose() * Y;

        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose(); 

        if (R.determinant() < 0) {
            Eigen::Matrix3d V = svd.matrixV();
            V.col(2) *= -1.0;
            R = V * svd.matrixU().transpose();
        }

        double s = svd.singularValues().sum() / X.squaredNorm();

        return (s * X * R).rowwise() + center_tgt;
    }
};


class ProbabilisticDTW {
public:
    static double compute_score(const std::vector<Eigen::VectorXd>& user_seq,
                                const std::vector<Eigen::VectorXd>& ref_seq,
                                const std::vector<Eigen::MatrixXd>& user_covs) {
        
        int N = user_seq.size(); // Frames in user's rep
        int M = ref_seq.size();  // Frames in professional's rep
        if (N == 0 || M == 0) return 0.0;

        std::vector<std::vector<double>> dp(N + 1, std::vector<double>(M + 1, 1e9));
        dp[0][0] = 0.0;

        for (int i = 1; i <= N; ++i) {
            for (int j = 1; j <= M; ++j) {
                Eigen::VectorXd diff = user_seq[i - 1] - ref_seq[j - 1];
                
                Eigen::MatrixXd cov_inv = user_covs[i - 1].inverse();
                double mahalanobis_sq = diff.transpose() * cov_inv * diff;
                double cost = std::sqrt(mahalanobis_sq);

                // Find the cheapest path through the grid (handles fast and slow reps perfectly)
                double min_prev = std::min({ dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] });
                dp[i][j] = cost + min_prev;
            }
        }
.
        double normalized_cost = dp[N][M] / std::sqrt(N * N + M * M);
        double form_score = 100.0 * std::exp(-0.05 * normalized_cost);
        return std::clamp(form_score, 0.0, 100.0);
    }
};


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