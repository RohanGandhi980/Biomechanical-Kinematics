import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, f1_score
import st_kinematics_cpp as st

# Configure matplotlib for IEEE paper style
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'figure.dpi': 300})

class ResearchPipeline():
    def __init__(self):
        print("[INIT] Loading UI-PRMD Matrices...")
        self.df_correct = pd.read_csv('Data_Correct.csv', header=None).values
        self.df_incorrect = pd.read_csv('Data_Incorrect.csv', header=None).values
        
    def extract_episodes(self, matrix, features=117):
        num_ep = matrix.shape[0] // features
        # Extract LKNE (Left Knee) 3D coordinates (Indices: 51, 52, 53)
        return [matrix[e*features : (e+1)*features][51:54, :].T for e in range(num_ep)]

    def inject_noise(self, trajectory, noise_std):
        """Simulates webcam Gaussian jitter"""
        noise = np.random.normal(0, noise_std, trajectory.shape)
        return trajectory + noise

    def simulate_occlusion(self, trajectory, drop_rate):
        """Simulates limb occlusion by zeroing out random frames"""
        traj_dropped = trajectory.copy()
        mask = np.random.rand(trajectory.shape[0]) < drop_rate
        traj_dropped[mask] = 0.0  # EKF must predict these
        return traj_dropped
    
    def run_ablation_study(self):
            # Define key biomechanical joints (x, y, z blocks in UI-PRMD)
            # Left Knee, Right Knee, Left Ankle, Right Ankle
            target_joints = [(51, 54), (60, 63), (54, 57), (63, 66)]
            
            variants = {
                "Baseline (Euclidean)": {"ekf": False, "se3": False},
                "+ SE(3) Alignment": {"ekf": False, "se3": True},
                "ST-Kinematics (Proposed)": {"ekf": True, "se3": True, "pdtw": True}
            }

            print("\n=== MULTI-JOINT ABLATION STUDY RESULTS ===")
            for name, config in variants.items():
                y_true, all_scores, latencies = [], [], []

                for label, dataset_matrix in [(1, self.df_correct), (0, self.df_incorrect)]:
                    num_ep = dataset_matrix.shape[0] // 117
                    
                    for e in range(num_ep):
                        ep_matrix = dataset_matrix[e*117 : (e+1)*117]
                        joint_scores = []
                        t0 = time.perf_counter()
                        
                        # Evaluate multiple joints to simulate Spatial-Temporal connections
                        for (start_idx, end_idx) in target_joints:
                            ep = ep_matrix[start_idx:end_idx, :].T
                            ref = np.mean([self.df_correct[i*117 : (i+1)*117][start_idx:end_idx, :].T for i in range(10)], axis=0)
                            
                            processed = st.STKinematicsEngine.apply_ekf(ep, 0.016) if config.get("ekf") else ep
                            
                            if config.get("se3"):
                                processed = st.STKinematicsEngine.align_se3(processed, ref)
                                
                            # Lower variance prior increases penalty for anomalies
                            var_prior = 10.0 if config.get("pdtw") else 1.0 
                            score = st.STKinematicsEngine.compute_pdtw(processed, ref, var_prior)
                            joint_scores.append(score)
                        
                        latencies.append((time.perf_counter() - t0) * 1000)
                        # Aggregate the multi-joint deviation
                        all_scores.append(-np.mean(joint_scores)) 
                        y_true.append(label)

                fpr, tpr, _ = roc_curve(y_true, all_scores)
                roc_auc = auc(fpr, tpr)
                print(f"{name:25} | ROC-AUC: {roc_auc:.4f} | Latency: {np.mean(latencies):.2f} ms")

                if name == "ST-Kinematics (Proposed)":
                    self.plot_roc(fpr, tpr, roc_auc)

    def plot_roc(self, fpr, tpr, roc_auc):
        plt.figure(figsize=(5, 4))
        plt.plot(fpr, tpr, color='navy', lw=2, label=f'Proposed (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve: Biomechanical Anomaly Detection')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('ieee_roc_curve.png')
        print("\n[FILE SAVED] ieee_roc_curve.png generated for manuscript.")

if __name__ == "__main__":
    pipeline = ResearchPipeline()
    pipeline.run_ablation_study()