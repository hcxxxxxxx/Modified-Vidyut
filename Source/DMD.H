/**
 * @file DMD.H
 * @brief Dynamic Mode Decomposition solver for Vidyut plasma simulation
 * 
 * This header provides DMD (Dynamic Mode Decomposition) functionality
 * for analyzing temporal dynamics in plasma simulations.
 * 
 * @author Generated for Vidyut plasma simulation
 * @date March 2026
 */

#ifndef VIDYUT_DMD_H
#define VIDYUT_DMD_H

#include <AMReX.H>
#include <AMReX_Vector.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PlotFileUtil.H>

#include <vector>
#include <complex>
#include <memory>
#include <string>

// Forward declarations
class IncrementalSVD;

namespace vidyut {

/**
 * @class DMDSolver
 * @brief Dynamic Mode Decomposition solver class
 * 
 * Implements various DMD algorithms including:
 * - Standard DMD
 * - Exact DMD  
 * - Streaming DMD
 */
class DMDSolver {

public:
    using Real = amrex::Real;
    using Complex = std::complex<Real>;
    using Matrix = amrex::Vector<amrex::Vector<Real>>;   // 使用AMReX Vector类型
    using ComplexMatrix = amrex::Vector<amrex::Vector<Complex>>;
    using Vector = amrex::Vector<Real>;
    using ComplexVector = amrex::Vector<Complex>;

private:
    // Data storage
    Matrix data_matrix_;              ///< Input data matrix (n_spatial x n_temporal)
    std::vector<Real> time_vector_;   ///< Time stamps
    Real dt_;                        ///< Time step
    int rank_;                       ///< SVD truncation rank
    Real tolerance_;                 ///< SVD tolerance
    
    // DMD results
    ComplexVector eigenvalues_;      ///< DMD eigenvalues
    ComplexMatrix modes_;            ///< DMD modes (n_spatial x n_modes)
    ComplexVector amplitudes_;       ///< Mode amplitudes
    Vector frequencies_;             ///< Oscillation frequencies
    Vector growth_rates_;            ///< Growth/decay rates
    
    // SVD components
    Matrix U_;                       ///< Left singular vectors
    Vector S_;                       ///< Singular values
    Matrix V_;                       ///< Right singular vectors
    
    // Incremental SVD for POD-based reduction
    std::unique_ptr<IncrementalSVD> pod_svd_;  ///< POD-based SVD solver
    
    // Current state tracking for iterative prediction
    Vector current_solution_;        ///< Current solution vector
    Real current_time_;              ///< Current time
    bool has_current_state_;         ///< Flag indicating if current state is set

    // DMD with control (DMDc) model: x_{k+1} = A x_k + B u_k
    Matrix A_dmdc_;                  ///< Identified state transition matrix
    Matrix B_dmdc_;                  ///< Identified control matrix
    bool has_dmdc_model_ = false;    ///< True after successful DMDc fit

    // Optional preprocessing / rank control
    bool enable_diagonal_scaling_ = false;    ///< Row-wise diagonal scaling switch
    Real auto_rank_energy_capture_ = 0.999;   ///< Auto rank target energy ratio
    Real scaling_eps_ = 1e-30;                ///< Small value to avoid divide-by-zero
    Real dmdc_ridge_lambda_ = 0.0;            ///< <=0 disabled; >0 ridge regularization for DMDc pseudoinverse
    Real dmdc_spectral_radius_cap_ = 0.0;     ///< <=0 disabled; >0 cap spectral radius of A in DMDc
    
    // Internal methods
    void perform_svd(const Matrix& X, Matrix& U, Vector& S, Matrix& V);
    void perform_pod_with_incremental_svd(const Matrix& X);  ///< POD using IncrementalSVD
    void apply_diagonal_scaling(const Matrix& in, Matrix& out, Vector& scales) const;
    int select_effective_rank(const Vector& singular_values) const;
    void matrix_multiply(const Matrix& A, const Matrix& B, Matrix& C);
    void matrix_transpose(const Matrix& A, Matrix& AT);
    void solve_eigenvalue_problem(const Matrix& A, ComplexVector& eigenvals, ComplexMatrix& eigenvecs);
    void solve_symmetric_eigenvalue_problem(const Matrix& A, Vector& eigenvals, Matrix& eigenvecs);
    Real matrix_norm(const Matrix& A);
    void print_matrix_info(const Matrix& A, const std::string& name);
    
public:
    /**
     * @brief Constructor
     * @param rank SVD truncation rank (0 for automatic)
     * @param tolerance SVD tolerance for rank determination
     */
    DMDSolver(int rank = 0, Real tolerance = 1e-12);
    
    /**
     * @brief Destructor
     */
    ~DMDSolver() = default;

    /**
     * @brief Configure auto-rank target energy capture (used when rank<=0)
     * @param energy_capture cumulative energy ratio in (0,1], e.g. 0.999
     */
    void set_auto_rank_energy_capture(Real energy_capture);

    /**
     * @brief Enable/disable row-wise diagonal scaling preprocessing
     * @param enable true to enable, false to disable
     */
    void set_diagonal_scaling_enabled(bool enable);

    /**
     * @brief Set optional spectral radius cap for DMDc A matrix
     * @param cap <=0 disables cap; >0 enforces rho(A)<=cap via uniform scaling
     */
    void set_dmdc_spectral_radius_cap(Real cap);

    /**
     * @brief Set optional ridge parameter for DMDc pseudoinverse
     * @param lambda <=0 disables ridge; >0 applies filter s/(s^2+lambda^2)
     */
    void set_dmdc_ridge_lambda(Real lambda);
    
    /**
     * @brief Load data from Vidyut simulation
     * @param data_file Path to potential data matrix file
     * @param time_file Path to time vector file
     * @return Success flag
     */
    bool load_vidyut_data(const std::string& data_file = "potential_data_matrix.txt",
                         const std::string& time_file = "time_vector.txt");
    
    /**
     * @brief Set data matrix directly
     * @param data Data matrix (n_spatial x n_temporal)
     * @param times Time vector
     */
    void set_data(const Matrix& data, const Vector& times);
    
    /**
     * @brief Run standard DMD algorithm
     * @return Success flag
     */
    bool run_standard_dmd();
    
    /**
     * @brief Run exact DMD algorithm
     * @return Success flag
     */
    bool run_exact_dmd();
    
    /**
     * @brief Run streaming DMD algorithm
     * @param forgetting_factor Forgetting factor for streaming (0.9-0.99)
     * @return Success flag
     */
    bool run_streaming_dmd(Real forgetting_factor = 0.99);
    
    /**
     * @brief Run DMD analysis on right-hand side data
     * @param state_data State snapshots [x1, x2, ..., x_m]
     * @param rhs_data Right-hand side snapshots [f1, f2, ..., f_m]
     * @param times Time vector (optional)
     * @return Success flag
     * 
     * This method performs state-to-RHS DMD: X = states, Y = RHS
     * Analyzes how RHS evolves given state changes: dx/dt = f(x)
     */
    bool run_state_rhs_dmd(const Matrix& state_data, const Matrix& rhs_data, 
                          const Vector& times = {});

    /**
     * @brief Run DMD with control (DMDc)
     * @param state_data State snapshots matrix [n_state x n_snapshots]
     * @param input_data Control/input snapshots [n_input x (n_snapshots-1)]
     * @param times Optional time vector for states (length n_snapshots)
     * @return Success flag
     */
    bool run_dmdc(const Matrix& state_data, const Matrix& input_data,
                  const Vector& times = {});
    
    /**
     * @brief Reconstruct data using DMD modes
     * @param mode_indices Indices of modes to use (empty for all)
     * @param time_indices Time indices to reconstruct (empty for all)
     * @return Reconstructed data matrix
     */
    Matrix reconstruct_data(const std::vector<int>& mode_indices = {},
                           const std::vector<int>& time_indices = {});
    
    /**
     * @brief Predict future time steps using DMD
     * @param n_predict Number of future steps to predict
     * @param mode_indices Indices of modes to use for prediction (empty for all)
     * @return Predicted data matrix [spatial_points x n_predict]
     */
    Matrix predict_future_steps(int n_predict, const std::vector<int>& mode_indices = {});

    /**
     * @brief Predict future states using identified DMDc model and known future inputs
     * @param future_inputs Future input matrix [n_input x n_predict]
     * @param initial_state Optional initial state (if empty, uses last state snapshot)
     * @return Predicted state matrix [n_state x n_predict]
     */
    Matrix predict_future_steps_with_control(const Matrix& future_inputs,
                                            const Vector& initial_state = {});
    
    /**
     * @brief Predict at specific future time points
     * @param future_times Vector of future time points to predict
     * @param mode_indices Indices of modes to use for prediction (empty for all)  
     * @return Predicted data matrix [spatial_points x future_times.size()]
     */
    Matrix predict_at_times(const Vector& future_times, const std::vector<int>& mode_indices = {});
    
    /**
     * @brief Predict single next step solution
     * @param mode_indices Indices of modes to use for prediction (empty for all)
     * @return Predicted solution at next time step [spatial_points]
     */
    Vector predict_next_step(const std::vector<int>& mode_indices = {});
    
    /**
     * @brief Update DMD model with new solution and compute next step
     * @param new_solution Current step solution to add to the model
     * @param current_time Current time
     * @param mode_indices Modes to use for prediction (empty for all)
     * @return Predicted solution for next time step
     */
    Vector update_and_predict(const Vector& new_solution, Real current_time, 
                             const std::vector<int>& mode_indices = {});
    
    /**
     * @brief Set current solution for iterative prediction
     * @param current_solution Current solution vector
     * @param current_time Current time
     */
    void set_current_solution(const Vector& current_solution, Real current_time);
    
    /**
     * @brief Analyze stability of DMD modes
     * @param stable_modes Output: indices of stable modes
     * @param unstable_modes Output: indices of unstable modes
     */
    void analyze_stability(std::vector<int>& stable_modes, 
                          std::vector<int>& unstable_modes);
    
    /**
     * @brief Export DMD results to files
     * @param prefix File prefix for output files
     */
    void export_results(const std::string& prefix = "dmd_results");
    
    /**
     * @brief Print DMD analysis summary
     */
    void print_summary();
    
    // Getters
    const ComplexVector& get_eigenvalues() const { return eigenvalues_; }
    const ComplexMatrix& get_modes() const { return modes_; }
    const ComplexVector& get_amplitudes() const { return amplitudes_; }
    const Vector& get_frequencies() const { return frequencies_; }
    const Vector& get_growth_rates() const { return growth_rates_; }
    const Matrix& get_data_matrix() const { return data_matrix_; }
    
    int get_n_modes() const { return eigenvalues_.size(); }
    int get_n_spatial() const { return data_matrix_.size(); }
    int get_n_temporal() const { return data_matrix_.empty() ? 0 : data_matrix_[0].size(); }
};

/**
 * @brief Utility functions for DMD analysis
 */
namespace dmd_utils {
    
    /**
     * @brief Compute reconstruction error
     * @param original Original data matrix
     * @param reconstructed Reconstructed data matrix
     * @return Relative error
     */
    amrex::Real compute_reconstruction_error(const DMDSolver::Matrix& original,
                                           const DMDSolver::Matrix& reconstructed);
    
    /**
     * @brief Find dominant modes based on amplitude
     * @param amplitudes Mode amplitudes
     * @param n_modes Number of dominant modes to return
     * @return Indices of dominant modes
     */
    std::vector<int> find_dominant_modes(const DMDSolver::ComplexVector& amplitudes,
                                       int n_modes);
    
    /**
     * @brief Filter modes by frequency range
     * @param frequencies Mode frequencies
     * @param freq_min Minimum frequency
     * @param freq_max Maximum frequency
     * @return Indices of modes in frequency range
     */
    std::vector<int> filter_modes_by_frequency(const DMDSolver::Vector& frequencies,
                                             amrex::Real freq_min, 
                                             amrex::Real freq_max);
}

} // namespace vidyut

#endif // VIDYUT_DMD_H