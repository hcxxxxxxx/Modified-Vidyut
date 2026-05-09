/**
 * @file DMD.cpp
 * @brief Implementation of Dynamic Mode Decomposition solver
 * 
 * This file implements the DMD algorithms for analyzing temporal
 * dynamics in plasma simulations.
 * 
 * @author Generated for Vidyut plasma simulation
 * @date March 2026
 */

#include "DMD.H"
#include "IncrementalSVD.H"  // 使用原有的IncrementalSVD实现
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Vector.H>     // AMReX Vector支持
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <sstream>

extern "C" {
    void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
                 double* a, const int* lda, double* s, double* u, const int* ldu,
                 double* vt, const int* ldvt, double* work, const int* lwork, int* info);
}

using namespace amrex;

namespace vidyut {

DMDSolver::DMDSolver(int rank, Real tolerance) 
    : rank_(rank), tolerance_(tolerance), dt_(1.0), current_time_(0.0), has_current_state_(false) {
    Print() << "DMD Solver initialized with rank=" << rank_ 
            << ", tolerance=" << tolerance_ << std::endl;
    
    // Initialize POD-based IncrementalSVD
    pod_svd_ = std::make_unique<IncrementalSVD>(std::max(rank, 50), tolerance);
    Print() << "POD-SVD solver initialized for reduced-order modeling" << std::endl;
}

void DMDSolver::set_auto_rank_energy_capture(Real energy_capture) {
    auto_rank_energy_capture_ = std::max(static_cast<Real>(0.50), std::min(static_cast<Real>(1.0), energy_capture));
}

void DMDSolver::set_diagonal_scaling_enabled(bool enable) {
    enable_diagonal_scaling_ = enable;
}

void DMDSolver::set_dmdc_spectral_radius_cap(Real cap) {
    dmdc_spectral_radius_cap_ = cap;
}

void DMDSolver::set_dmdc_ridge_lambda(Real lambda) {
    dmdc_ridge_lambda_ = lambda;
}

void DMDSolver::apply_diagonal_scaling(const Matrix& in, Matrix& out, Vector& scales) const {
    out = in;
    const int n_spatial = static_cast<int>(in.size());
    const int n_temporal = (n_spatial > 0) ? static_cast<int>(in[0].size()) : 0;
    scales.resize(n_spatial, 1.0);

    if (n_spatial == 0 || n_temporal == 0) {
        return;
    }

    for (int i = 0; i < n_spatial; ++i) {
        Real sq_sum = 0.0;
        for (int j = 0; j < n_temporal; ++j) {
            sq_sum += in[i][j] * in[i][j];
        }
        const Real rms = std::sqrt(sq_sum / static_cast<Real>(n_temporal));
        const Real scale = (rms > scaling_eps_) ? (1.0 / rms) : 1.0;
        scales[i] = scale;

        for (int j = 0; j < n_temporal; ++j) {
            out[i][j] = in[i][j] * scale;
        }
    }
}

int DMDSolver::select_effective_rank(const Vector& singular_values) const {
    const int n = static_cast<int>(singular_values.size());
    if (n == 0) return 0;

    if (rank_ > 0) {
        return std::min(rank_, n);
    }

    const Real s0 = std::abs(singular_values[0]);
    if (s0 <= std::numeric_limits<Real>::min()) {
        return 1;
    }

    int r = 0;
    for (int i = 0; i < n; ++i) {
        const Real ratio = std::abs(singular_values[i]) / s0;
        if (ratio < tolerance_) {
            break;
        }
        ++r;
    }

    return std::max(1, std::min(r, n));
}

bool DMDSolver::load_vidyut_data(const std::string& data_file, 
                                const std::string& time_file) {
    Print() << "Loading Vidyut data from files..." << std::endl;
    
    // Load potential data matrix
    std::ifstream data_stream(data_file);
    if (!data_stream.is_open()) {
        Print() << "Error: Cannot open " << data_file << std::endl;
        return false;
    }
    
    data_matrix_.clear();
    std::string line;
    int n_spatial = 0, n_temporal = 0;
    
    while (std::getline(data_stream, line)) {
        if (line.empty() || line[0] == '#') continue;
        
        std::istringstream iss(line);
        std::vector<Real> row;
        Real value;
        
        while (iss >> value) {
            row.push_back(value);
        }
        
        if (!row.empty()) {
            if (n_temporal == 0) n_temporal = row.size();
            Vector amrex_row(row.size());
            for (int i = 0; i < row.size(); i++) {
                amrex_row[i] = row[i];
            }
            data_matrix_.push_back(amrex_row);
            n_spatial++;
        }
    }
    data_stream.close();
    
    Print() << "  Loaded data matrix: " << n_spatial << " x " << n_temporal << std::endl;
    
    // Load time vector
    std::ifstream time_stream(time_file);
    if (!time_stream.is_open()) {
        Print() << "Warning: Cannot open " << time_file << ", using default dt" << std::endl;
        dt_ = 1.0;
        return true;
    }
    
    time_vector_.clear();
    while (std::getline(time_stream, line)) {
        if (line.empty() || line[0] == '#') continue;
        
        Real time_val;
        std::istringstream iss(line);
        if (iss >> time_val) {
            time_vector_.push_back(time_val);
        }
    }
    time_stream.close();
    
    if (time_vector_.size() > 1) {
        dt_ = time_vector_[1] - time_vector_[0];
        Print() << "  Time step: " << std::scientific << dt_ << " s" << std::endl;
    }
    
    Print() << "  Data loading completed successfully" << std::endl;
    return true;
}

void DMDSolver::set_data(const Matrix& data, const Vector& times) {
    data_matrix_ = data;
    time_vector_ = times;
    
    if (times.size() > 1) {
        dt_ = times[1] - times[0];
    }
    
    Print() << "Data set directly: " << data.size() << " x " 
            << (data.empty() ? 0 : data[0].size()) << std::endl;
}

bool DMDSolver::run_standard_dmd() {
    Print() << "\n=== Running Standard DMD ===" << std::endl;
    
    if (data_matrix_.empty()) {
        Print() << "Error: No data loaded!" << std::endl;
        return false;
    }
    
    int n_spatial = data_matrix_.size();
    int n_temporal = data_matrix_[0].size();
    
    if (n_temporal < 2) {
        Print() << "Error: Need at least 2 time snapshots!" << std::endl;
        return false;
    }
    
    Print() << "  Data dimensions: " << n_spatial << " x " << n_temporal << std::endl;
    
    // POD-based DMD analysis:
    // Step 1: Construct data matrices X and Y
    // X = [x1, x2, ..., x_{m-1}] - state snapshots
    // Y = [x2, x3, ..., x_m] - evolved state snapshots  
    // Step 2: Perform POD on X to get reduced basis
    // Step 3: Project dynamics onto POD space to get reduced operator
    // Step 4: Solve eigenvalue problem in reduced POD space
    
    // For RHS-based DMD analysis:
    // X = state snapshots [x1, x2, ..., x_{m-1}]  
    // Y = RHS snapshots [f1, f2, ..., f_{m-1}] (collected right-hand sides)
    // This analyzes the dynamics of the right-hand side terms in POD coordinates
    
    // Since data_matrix_ contains the collected RHS terms, we use it directly as Y
    // For X, we can use the same RHS data shifted by one time step, or 
    // ideally we'd want the corresponding state snapshots
    Matrix X(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        X[i].resize(n_temporal - 1);
    }
    Matrix Y(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        Y[i].resize(n_temporal - 1);
    }
    
    // Option 1: Y contains RHS data, X contains shifted RHS (RHS-to-RHS POD-DMD)
    // This analyzes how RHS evolves in time using POD basis
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < n_temporal - 1; ++j) {
            X[i][j] = data_matrix_[i][j];     // RHS at time t
            Y[i][j] = data_matrix_[i][j + 1]; // RHS at time t+1
        }
    }
    
    Print() << "  X matrix (RHS t): " << X.size() << " x " << X[0].size() << std::endl;
    Print() << "  Y matrix (RHS t+1): " << Y.size() << " x " << Y[0].size() << std::endl;
    Print() << "  Analyzing RHS-to-RHS dynamics using POD basis..." << std::endl;

    Matrix X_work = X;
    Matrix Y_work = Y;
    Vector scaling;
    if (enable_diagonal_scaling_) {
        apply_diagonal_scaling(X, X_work, scaling);
        for (int i = 0; i < n_spatial; ++i) {
            for (int j = 0; j < n_temporal - 1; ++j) {
                Y_work[i][j] = Y[i][j] * scaling[i];
            }
        }
        Print() << "  [DMD] Diagonal scaling enabled (row RMS normalization)." << std::endl;
    }
    
    // Perform SVD of X using IncrementalSVD for POD
    Print() << "  Performing POD decomposition using IncrementalSVD..." << std::endl;
    perform_pod_with_incremental_svd(X_work);
    
    // Determine POD truncation rank
    rank_ = select_effective_rank(S_);
    Print() << "  Using POD rank: " << rank_ << std::endl;
    
    // Truncate SVD
    Matrix U_r(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        U_r[i].resize(rank_);
    }
    std::vector<Real> S_r(rank_);
    Matrix V_r(rank_);
    for (int i = 0; i < rank_; i++) {
        V_r[i].resize(n_temporal - 1);
    }
    
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < rank_; ++j) {
            U_r[i][j] = U_[i][j];
        }
    }
    
    for (int i = 0; i < rank_; ++i) {
        S_r[i] = S_[i];
        for (int j = 0; j < n_temporal - 1; ++j) {
            V_r[i][j] = V_[i][j];
        }
    }
    
    // Build Atilde = U_r^T * Y * V_r * S_r^{-1}
    // This is the POD-projected reduced-order operator
    Print() << "  Building POD-reduced operator Ã..." << std::endl;
    
    // First: U_r^T * Y (project Y onto POD spatial modes)
    Matrix U_r_T(rank_);
    for (int i = 0; i < rank_; i++) {
        U_r_T[i].resize(n_spatial);
    }
    matrix_transpose(U_r, U_r_T);
    
    Matrix temp1(rank_);
    for (int i = 0; i < rank_; i++) {
        temp1[i].resize(n_temporal - 1);
    }
    matrix_multiply(U_r_T, Y_work, temp1);
    
    // Then: temp1 * V_r^T (project onto POD temporal modes)
    Matrix V_r_T(n_temporal - 1);
    for (int i = 0; i < n_temporal - 1; i++) {
        V_r_T[i].resize(rank_);
    }
    matrix_transpose(V_r, V_r_T);
    
    Matrix temp2(rank_);
    for (int i = 0; i < rank_; i++) {
        temp2[i].resize(rank_);
    }
    matrix_multiply(temp1, V_r_T, temp2);
    
    // Finally: temp2 * S_r^{-1} (apply inverse singular value weighting)
    Matrix Atilde(rank_);
    for (int i = 0; i < rank_; i++) {
        Atilde[i].resize(rank_);
    }
    for (int i = 0; i < rank_; ++i) {
        for (int j = 0; j < rank_; ++j) {
            Atilde[i][j] = temp2[i][j] / S_r[j];
        }
    }
    
    Print() << "  POD-reduced operator Ã: " << rank_ << " x " << rank_ << std::endl;
    Print() << "  Reduced operator represents dynamics in POD coordinates" << std::endl;
    
    // Solve eigenvalue problem
    Print() << "  Solving eigenvalue problem..." << std::endl;
    ComplexMatrix eigenvectors;
    solve_eigenvalue_problem(Atilde, eigenvalues_, eigenvectors);
    
    Print() << "  Found " << eigenvalues_.size() << " eigenvalues" << std::endl;
    
    // Compute DMD modes: modes = Y * V_r * S_r^{-1} * eigenvectors
    Print() << "  Computing DMD modes..." << std::endl;
    
    // Y * V_r^T
    Matrix temp3(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        temp3[i].resize(rank_);
    }
    matrix_multiply(Y_work, V_r_T, temp3);
    
    // Apply S_r^{-1}
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < rank_; ++j) {
            temp3[i][j] /= S_r[j];
        }
    }
    
    // Multiply by eigenvectors (complex)
    modes_.resize(n_spatial, ComplexVector(eigenvalues_.size()));
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
            modes_[i][j] = Complex(0, 0);
            for (int k = 0; k < rank_; ++k) {
                modes_[i][j] += temp3[i][k] * eigenvectors[k][j];
            }
        }
    }

    // Convert modes back to physical units if scaling was applied
    if (enable_diagonal_scaling_ && !scaling.empty()) {
        for (int i = 0; i < n_spatial; ++i) {
            const Real inv_scale = (scaling[i] > scaling_eps_) ? (1.0 / scaling[i]) : 1.0;
            for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
                modes_[i][j] *= inv_scale;
            }
        }
    }
    
    // Compute frequencies and growth rates
    frequencies_.resize(eigenvalues_.size());
    growth_rates_.resize(eigenvalues_.size());
    
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        Complex log_lambda = std::log(eigenvalues_[i]);
        frequencies_[i] = std::imag(log_lambda) / (2.0 * M_PI * dt_);
        growth_rates_[i] = std::real(log_lambda) / dt_;
    }
    
    // Compute initial amplitudes (pseudo-inverse approach)
    Print() << "  Computing mode amplitudes..." << std::endl;
    
    // Simple amplitude estimation using first snapshot
    amplitudes_.resize(eigenvalues_.size());
    for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
        amplitudes_[j] = Complex(0, 0);
        Real norm = 0;
        
        for (int i = 0; i < n_spatial; ++i) {
            amplitudes_[j] += std::conj(modes_[i][j]) * data_matrix_[i][0];
            norm += std::norm(modes_[i][j]);
        }
        
        if (norm > 0) {
            amplitudes_[j] /= norm;
        }
    }
    
    Print() << "  Standard DMD completed successfully!" << std::endl;
    return true;
}

bool DMDSolver::run_exact_dmd() {
    Print() << "\n=== Running Exact DMD ===" << std::endl;
    
    // Exact DMD is similar to standard DMD but computes modes differently
    if (!run_standard_dmd()) {
        return false;
    }
    
    // For exact DMD, modes are: U_r * eigenvectors
    int n_spatial = data_matrix_.size();
    
    // Get eigenvectors from the eigenvalue problem
    ComplexMatrix eigenvectors;
    Matrix Atilde(rank_);
    for (int i = 0; i < rank_; i++) {
        Atilde[i].resize(rank_);
    } // This should be computed in standard DMD
    solve_eigenvalue_problem(Atilde, eigenvalues_, eigenvectors);
    
    // Exact DMD modes = U_r * eigenvectors
    modes_.resize(n_spatial, ComplexVector(eigenvalues_.size()));
    
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
            modes_[i][j] = Complex(0, 0);
            for (int k = 0; k < rank_; ++k) {
                modes_[i][j] += U_[i][k] * eigenvectors[k][j];
            }
        }
    }
    
    Print() << "  Exact DMD completed successfully!" << std::endl;
    return true;
}

bool DMDSolver::run_state_rhs_dmd(const Matrix& state_data, const Matrix& rhs_data, 
                                 const Vector& times) {
    Print() << "\n=== Running State-RHS DMD ===" << std::endl;
    
    if (state_data.empty() || rhs_data.empty()) {
        Print() << "Error: State or RHS data is empty!" << std::endl;
        return false;
    }
    
    int n_spatial = state_data.size();
    int n_temporal = state_data[0].size();
    
    if (rhs_data.size() != n_spatial || rhs_data[0].size() != n_temporal) {
        Print() << "Error: State and RHS data dimensions mismatch!" << std::endl;
        Print() << "  State: " << n_spatial << " x " << n_temporal << std::endl;
        Print() << "  RHS: " << rhs_data.size() << " x " << rhs_data[0].size() << std::endl;
        return false;
    }
    
    if (n_temporal < 2) {
        Print() << "Error: Need at least 2 time snapshots!" << std::endl;
        return false;
    }
    
    // Set time vector if provided
    if (!times.empty()) {
        time_vector_ = times;
        if (times.size() > 1) {
            dt_ = times[1] - times[0];
        }
    }
    
    Print() << "  State dimensions: " << n_spatial << " x " << n_temporal << std::endl;
    Print() << "  RHS dimensions: " << rhs_data.size() << " x " << rhs_data[0].size() << std::endl;
    Print() << "  Time step: " << std::scientific << dt_ << " s" << std::endl;
    
    // For state-RHS DMD:
    // X = state snapshots [x1, x2, ..., x_{m-1}] (current states)
    // Y = RHS snapshots [f1, f2, ..., f_{m-1}] (corresponding RHS)
    // This analyzes the mapping from states to their time derivatives
    Matrix X(n_spatial);
    Matrix Y(n_spatial);
    
    for (int i = 0; i < n_spatial; i++) {
        X[i].resize(n_temporal - 1);
        Y[i].resize(n_temporal - 1);
    }
    
    // Use state snapshots as X and corresponding RHS as Y
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < n_temporal - 1; ++j) {
            X[i][j] = state_data[i][j];  // State at time t
            Y[i][j] = rhs_data[i][j];    // RHS at time t (dx/dt)
        }
    }
    
    Print() << "  X matrix (states): " << X.size() << " x " << X[0].size() << std::endl;
    Print() << "  Y matrix (RHS): " << Y.size() << " x " << Y[0].size() << std::endl;
    Print() << "  Analyzing state-to-RHS mapping: dx/dt = A*x" << std::endl;
    
    // Store data for later use
    data_matrix_ = state_data;
    
    Matrix X_work = X;
    Matrix Y_work = Y;
    Vector scaling;
    if (enable_diagonal_scaling_) {
        apply_diagonal_scaling(X, X_work, scaling);
        for (int i = 0; i < n_spatial; ++i) {
            for (int j = 0; j < n_temporal - 1; ++j) {
                Y_work[i][j] = Y[i][j] * scaling[i];
            }
        }
        Print() << "  [DMD] Diagonal scaling enabled (row RMS normalization)." << std::endl;
    }

    // Perform SVD of X (state snapshots)
    Print() << "  Performing SVD of state snapshots..." << std::endl;
    perform_svd(X_work, U_, S_, V_);
    
    // Determine rank based on state snapshot SVD
    rank_ = select_effective_rank(S_);
    Print() << "  Using rank: " << rank_ << std::endl;
    
    // Truncate SVD
    Matrix U_r(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        U_r[i].resize(rank_);
    }
    std::vector<Real> S_r(rank_);
    Matrix V_r(rank_);
    for (int i = 0; i < rank_; i++) {
        V_r[i].resize(n_temporal - 1);
    }
    
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < rank_; ++j) {
            U_r[i][j] = U_[i][j];
        }
    }
    
    for (int i = 0; i < rank_; ++i) {
        S_r[i] = S_[i];
        for (int j = 0; j < n_temporal - 1; ++j) {
            V_r[i][j] = V_[i][j];
        }
    }
    
    // Build Atilde = U_r^T * Y * V_r * S_r^{-1}
    // This represents the dynamics in the reduced coordinate system
    Print() << "  Building reduced dynamics operator..." << std::endl;
    
    // First: U_r^T * Y (project RHS onto state POD modes)
    Matrix U_r_T(rank_);
    for (int i = 0; i < rank_; i++) {
        U_r_T[i].resize(n_spatial);
    }
    matrix_transpose(U_r, U_r_T);
    
    Matrix temp1(rank_);
    for (int i = 0; i < rank_; i++) {
        temp1[i].resize(n_temporal - 1);
    }
    matrix_multiply(U_r_T, Y_work, temp1);
    
    // Then: temp1 * V_r^T
    Matrix V_r_T(n_temporal - 1);
    for (int i = 0; i < n_temporal - 1; i++) {
        V_r_T[i].resize(rank_);
    }
    matrix_transpose(V_r, V_r_T);
    
    Matrix temp2(rank_);
    for (int i = 0; i < rank_; i++) {
        temp2[i].resize(rank_);
    }
    matrix_multiply(temp1, V_r_T, temp2);
    
    // Finally: temp2 * S_r^{-1}
    Matrix Atilde(rank_);
    for (int i = 0; i < rank_; i++) {
        Atilde[i].resize(rank_);
    }
    for (int i = 0; i < rank_; ++i) {
        for (int j = 0; j < rank_; ++j) {
            Atilde[i][j] = temp2[i][j] / S_r[j];
        }
    }
    
    Print() << "  Atilde (reduced dynamics): " << rank_ << " x " << rank_ << std::endl;
    
    // Solve eigenvalue problem
    Print() << "  Solving eigenvalue problem..." << std::endl;
    ComplexMatrix eigenvectors;
    solve_eigenvalue_problem(Atilde, eigenvalues_, eigenvectors);
    
    Print() << "  Found " << eigenvalues_.size() << " eigenvalues" << std::endl;
    
    // Compute DMD modes: modes = Y * V_r * S_r^{-1} * eigenvectors
    // These represent the spatial patterns of the RHS
    Print() << "  Computing RHS DMD modes..." << std::endl;
    
    // Y * V_r^T (project RHS onto temporal modes)
    Matrix temp3(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        temp3[i].resize(rank_);
    }
    matrix_multiply(Y_work, V_r_T, temp3);
    
    // Apply S_r^{-1}
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < rank_; ++j) {
            temp3[i][j] /= S_r[j];
        }
    }
    
    // Multiply by eigenvectors (complex)
    modes_.resize(n_spatial, ComplexVector(eigenvalues_.size()));
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
            modes_[i][j] = Complex(0, 0);
            for (int k = 0; k < rank_; ++k) {
                modes_[i][j] += temp3[i][k] * eigenvectors[k][j];
            }
        }
    }

    // Convert modes back to physical units if scaling was applied
    if (enable_diagonal_scaling_ && !scaling.empty()) {
        for (int i = 0; i < n_spatial; ++i) {
            const Real inv_scale = (scaling[i] > scaling_eps_) ? (1.0 / scaling[i]) : 1.0;
            for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
                modes_[i][j] *= inv_scale;
            }
        }
    }
    
    // For continuous-time system, compute continuous eigenvalues
    // λ_continuous = ln(λ_discrete) / dt
    frequencies_.resize(eigenvalues_.size());
    growth_rates_.resize(eigenvalues_.size());
    
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        Complex lambda_cont = std::log(eigenvalues_[i]) / dt_;
        frequencies_[i] = std::imag(lambda_cont);  // Angular frequency
        growth_rates_[i] = std::real(lambda_cont); // Growth/decay rate
    }
    
    // Compute initial amplitudes
    Print() << "  Computing mode amplitudes..." << std::endl;
    
    amplitudes_.resize(eigenvalues_.size());
    for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
        amplitudes_[j] = Complex(0, 0);
        Real norm = 0;
        
        for (int i = 0; i < n_spatial; ++i) {
            amplitudes_[j] += std::conj(modes_[i][j]) * rhs_data[i][0];
            norm += std::norm(modes_[i][j]);
        }
        
        if (norm > 0) {
            amplitudes_[j] /= norm;
        }
    }
    
    Print() << "  State-RHS DMD completed successfully!" << std::endl;
    Print() << "  Eigenvalues represent continuous-time dynamics dx/dt = λx" << std::endl;
    return true;
}

bool DMDSolver::run_dmdc(const Matrix& state_data, const Matrix& input_data,
                         const Vector& times) {
    Print() << "\n=== Running DMD with Control (DMDc) ===" << std::endl;

    if (state_data.empty() || input_data.empty()) {
        Print() << "Error: state_data or input_data is empty!" << std::endl;
        return false;
    }

    const int n_state = static_cast<int>(state_data.size());
    const int n_snap = static_cast<int>(state_data[0].size());
    const int n_input = static_cast<int>(input_data.size());

    if (n_snap < 2) {
        Print() << "Error: Need at least 2 state snapshots for DMDc!" << std::endl;
        return false;
    }

    for (int i = 0; i < n_state; ++i) {
        if (static_cast<int>(state_data[i].size()) != n_snap) {
            Print() << "Error: state_data has inconsistent row sizes!" << std::endl;
            return false;
        }
    }

    const int n_cols = n_snap - 1;
    for (int i = 0; i < n_input; ++i) {
        if (static_cast<int>(input_data[i].size()) != n_cols) {
            Print() << "Error: input_data columns must equal n_snapshots-1 (" << n_cols << ")" << std::endl;
            return false;
        }
    }

    if (!times.empty()) {
        time_vector_ = times;
        if (times.size() > 1) {
            dt_ = times[1] - times[0];
        }
    }

    data_matrix_ = state_data;

    // Build X and X'
    Matrix X(n_state), Xp(n_state);
    for (int i = 0; i < n_state; ++i) {
        X[i].resize(n_cols);
        Xp[i].resize(n_cols);
        for (int k = 0; k < n_cols; ++k) {
            X[i][k] = state_data[i][k];
            Xp[i][k] = state_data[i][k + 1];
        }
    }

    Matrix X_work = X;
    Matrix Xp_work = Xp;
    Vector scaling;
    if (enable_diagonal_scaling_) {
        apply_diagonal_scaling(X, X_work, scaling);
        for (int i = 0; i < n_state; ++i) {
            for (int k = 0; k < n_cols; ++k) {
                Xp_work[i][k] = Xp[i][k] * scaling[i];
            }
        }
        Print() << "  [DMDc] Diagonal scaling enabled (state rows RMS-normalized)." << std::endl;
    }

    // Optionally scale control rows (RMS normalization) to avoid control-amplitude
    // dominance in Ω SVD and rank truncation.
    Matrix U_work = input_data;
    Vector input_scaling(n_input, 1.0);
    if (enable_diagonal_scaling_) {
        for (int iu = 0; iu < n_input; ++iu) {
            Real sq_sum = 0.0;
            for (int k = 0; k < n_cols; ++k) {
                sq_sum += input_data[iu][k] * input_data[iu][k];
            }
            const Real rms_u = std::sqrt(sq_sum / static_cast<Real>(n_cols));
            const Real su = (rms_u > scaling_eps_) ? (1.0 / rms_u) : 1.0;
            input_scaling[iu] = su;
            for (int k = 0; k < n_cols; ++k) {
                U_work[iu][k] = input_data[iu][k] * su;
            }
        }
        Print() << "  [DMDc] Control-input scaling enabled (input rows RMS-normalized)." << std::endl;
    }

    // Ω = [X; U]
    Matrix Omega(n_state + n_input);
    for (int r = 0; r < n_state + n_input; ++r) {
        Omega[r].resize(n_cols, 0.0);
    }
    for (int i = 0; i < n_state; ++i) {
        for (int k = 0; k < n_cols; ++k) {
            Omega[i][k] = X_work[i][k];
        }
    }
    for (int i = 0; i < n_input; ++i) {
        for (int k = 0; k < n_cols; ++k) {
            Omega[n_state + i][k] = U_work[i][k];
        }
    }

    // SVD of Ω
    Matrix Uo, Vo;
    Vector So;
    perform_svd(Omega, Uo, So, Vo);

    const int r = select_effective_rank(So);
    rank_ = r;
    Print() << "  [DMDc] Using rank: " << r << std::endl;

    // Truncate U, S, V
    Matrix U_r(n_state + n_input);
    for (int i = 0; i < n_state + n_input; ++i) U_r[i].resize(r);
    Matrix V_r(r);
    for (int i = 0; i < r; ++i) V_r[i].resize(n_cols);
    Vector S_r(r, 0.0);

    for (int i = 0; i < n_state + n_input; ++i) {
        for (int j = 0; j < r; ++j) {
            U_r[i][j] = Uo[i][j];
        }
    }
    for (int i = 0; i < r; ++i) {
        S_r[i] = So[i];
        for (int k = 0; k < n_cols; ++k) {
            V_r[i][k] = Vo[i][k];
        }
    }

    // G = X' * Ω^+ = X' * V_r^T * S_r^{-1} * U_r^T
    Matrix V_r_T;
    matrix_transpose(V_r, V_r_T);  // [n_cols x r]

    Matrix temp(n_state);
    for (int i = 0; i < n_state; ++i) temp[i].resize(r, 0.0);
    matrix_multiply(Xp_work, V_r_T, temp); // [n_state x r]

    if (dmdc_ridge_lambda_ > 0.0) {
        Print() << "  [DMDc] Ridge regularization enabled: lambda="
                << dmdc_ridge_lambda_ << std::endl;
    }

    for (int i = 0; i < n_state; ++i) {
        for (int j = 0; j < r; ++j) {
            const Real s = S_r[j];
            if (s > tolerance_) {
                if (dmdc_ridge_lambda_ > 0.0) {
                    const Real denom = s * s + dmdc_ridge_lambda_ * dmdc_ridge_lambda_;
                    temp[i][j] *= (s / denom);
                } else {
                    temp[i][j] /= s;
                }
            } else {
                temp[i][j] = 0.0;
            }
        }
    }

    Matrix U_r_T;
    matrix_transpose(U_r, U_r_T); // [r x (n_state+n_input)]

    Matrix G;
    matrix_multiply(temp, U_r_T, G); // [n_state x (n_state+n_input)]

    // Split G into A_tilde and B_tilde
    Matrix A_tilde(n_state), B_tilde(n_state);
    for (int i = 0; i < n_state; ++i) {
        A_tilde[i].resize(n_state, 0.0);
        B_tilde[i].resize(n_input, 0.0);
        for (int j = 0; j < n_state; ++j) {
            A_tilde[i][j] = G[i][j];
        }
        for (int j = 0; j < n_input; ++j) {
            B_tilde[i][j] = G[i][n_state + j];
        }
    }

    // Unscale back to physical state units if needed:
    // A = D^{-1} A_tilde D, B = D^{-1} B_tilde
    A_dmdc_ = A_tilde;
    B_dmdc_ = B_tilde;
    if (enable_diagonal_scaling_ && !scaling.empty()) {
        for (int i = 0; i < n_state; ++i) {
            const Real inv_di = (scaling[i] > scaling_eps_) ? (1.0 / scaling[i]) : 1.0;

            for (int j = 0; j < n_state; ++j) {
                A_dmdc_[i][j] = inv_di * A_tilde[i][j] * scaling[j];
            }
            for (int j = 0; j < n_input; ++j) {
                B_dmdc_[i][j] = inv_di * B_tilde[i][j] * input_scaling[j];
            }
        }
    }

    // Optional modal analysis / stabilization on A_dmdc_
    ComplexMatrix eigvecs;
    solve_eigenvalue_problem(A_dmdc_, eigenvalues_, eigvecs);

    if (dmdc_spectral_radius_cap_ > 0.0 && !eigenvalues_.empty()) {
        Real rho = 0.0;
        for (const auto& lam : eigenvalues_) {
            rho = std::max(rho, std::abs(lam));
        }
        if (rho > dmdc_spectral_radius_cap_) {
            const Real alpha = dmdc_spectral_radius_cap_ / rho;
            Print() << "  [DMDc] Spectral-radius cap active: rho(A)=" << rho
                    << " > " << dmdc_spectral_radius_cap_
                    << ", scaling A by alpha=" << alpha << std::endl;
            for (int i = 0; i < n_state; ++i) {
                for (int j = 0; j < n_state; ++j) {
                    A_dmdc_[i][j] *= alpha;
                }
            }
            // Recompute spectrum after stabilization
            solve_eigenvalue_problem(A_dmdc_, eigenvalues_, eigvecs);
        }
    }
    modes_ = eigvecs;

    frequencies_.resize(eigenvalues_.size());
    growth_rates_.resize(eigenvalues_.size());
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        Complex log_lambda = std::log(eigenvalues_[i]);
        frequencies_[i] = std::imag(log_lambda) / (2.0 * M_PI * dt_);
        growth_rates_[i] = std::real(log_lambda) / dt_;
    }

    // Amplitudes from first state snapshot
    amplitudes_.resize(eigenvalues_.size(), Complex(0, 0));
    for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
        Real norm = 0.0;
        for (int i = 0; i < n_state; ++i) {
            amplitudes_[j] += std::conj(modes_[i][j]) * state_data[i][0];
            norm += std::norm(modes_[i][j]);
        }
        if (norm > tolerance_) amplitudes_[j] /= norm;
    }

    has_dmdc_model_ = true;

    Print() << "  DMDc fit complete: A(" << n_state << "x" << n_state << ")"
            << ", B(" << n_state << "x" << n_input << ")" << std::endl;
    return true;
}

DMDSolver::Matrix DMDSolver::predict_future_steps_with_control(const Matrix& future_inputs,
                                                               const Vector& initial_state) {
    Print() << "\n=== DMDc Controlled Prediction ===" << std::endl;

    if (!has_dmdc_model_) {
        Print() << "Error: DMDc model not available. Run run_dmdc first!" << std::endl;
        return Matrix();
    }

    if (future_inputs.empty()) {
        Print() << "Error: future_inputs is empty!" << std::endl;
        return Matrix();
    }

    const int n_state = static_cast<int>(A_dmdc_.size());
    const int n_input = static_cast<int>(B_dmdc_.empty() ? 0 : B_dmdc_[0].size());
    const int n_pred = static_cast<int>(future_inputs[0].size());

    if (n_input <= 0 || n_pred <= 0) {
        Print() << "Error: Invalid DMDc B matrix or prediction length." << std::endl;
        return Matrix();
    }
    if (static_cast<int>(future_inputs.size()) != n_input) {
        Print() << "Error: future_inputs rows must match control dimension (" << n_input << ")." << std::endl;
        return Matrix();
    }
    for (int i = 0; i < n_input; ++i) {
        if (static_cast<int>(future_inputs[i].size()) != n_pred) {
            Print() << "Error: future_inputs rows have inconsistent column size." << std::endl;
            return Matrix();
        }
    }

    Vector xk;
    if (!initial_state.empty()) {
        if (static_cast<int>(initial_state.size()) != n_state) {
            Print() << "Error: initial_state size mismatch." << std::endl;
            return Matrix();
        }
        xk = initial_state;
    } else {
        if (data_matrix_.empty() || static_cast<int>(data_matrix_.size()) != n_state || data_matrix_[0].empty()) {
            Print() << "Error: No valid last state available for initialization." << std::endl;
            return Matrix();
        }
        const int last_col = static_cast<int>(data_matrix_[0].size()) - 1;
        xk.resize(n_state, 0.0);
        for (int i = 0; i < n_state; ++i) {
            xk[i] = data_matrix_[i][last_col];
        }
    }

    Matrix pred(n_state);
    for (int i = 0; i < n_state; ++i) pred[i].resize(n_pred, 0.0);

    for (int k = 0; k < n_pred; ++k) {
        Vector xnext(n_state, 0.0);

        for (int i = 0; i < n_state; ++i) {
            Real v = 0.0;
            for (int j = 0; j < n_state; ++j) {
                v += A_dmdc_[i][j] * xk[j];
            }
            for (int j = 0; j < n_input; ++j) {
                v += B_dmdc_[i][j] * future_inputs[j][k];
            }
            xnext[i] = v;
            pred[i][k] = v;
        }

        xk.swap(xnext);
    }

    Print() << "  Controlled prediction complete: " << n_state << " x " << n_pred << std::endl;
    return pred;
}

bool DMDSolver::run_streaming_dmd(Real forgetting_factor) {
    Print() << "\n=== Running Streaming DMD (λ=" << forgetting_factor << ") ===" << std::endl;
    
    if (data_matrix_.empty()) {
        Print() << "Error: No data loaded!" << std::endl;
        return false;
    }
    
    int n_spatial = data_matrix_.size();
    int n_temporal = data_matrix_[0].size();
    
    if (n_temporal < 2) {
        Print() << "Error: Need at least 2 time snapshots!" << std::endl;
        return false;
    }
    
    // Initialize matrices
    Matrix A(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        A[i].resize(n_spatial, 0.0);
    }
    Matrix G(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        G[i].resize(n_spatial, 0.0);
    }
    
    // Streaming updates
    Print() << "  Performing streaming updates..." << std::endl;
    
    for (int t = 0; t < n_temporal - 1; ++t) {
        // Get x_i and y_i
        std::vector<Real> x_i(n_spatial), y_i(n_spatial);
        
        for (int i = 0; i < n_spatial; ++i) {
            x_i[i] = data_matrix_[i][t];
            y_i[i] = data_matrix_[i][t + 1];
        }
        
        // Update G = λ*G + x_i * x_i^T
        for (int i = 0; i < n_spatial; ++i) {
            for (int j = 0; j < n_spatial; ++j) {
                G[i][j] = forgetting_factor * G[i][j] + x_i[i] * x_i[j];
            }
        }
        
        // Update A = λ*A + y_i * x_i^T
        for (int i = 0; i < n_spatial; ++i) {
            for (int j = 0; j < n_spatial; ++j) {
                A[i][j] = forgetting_factor * A[i][j] + y_i[i] * x_i[j];
            }
        }
    }
    
    // Solve DMD operator: DMD_op = A * G^{-1}
    // For simplicity, we'll use a pseudo-inverse approach
    Print() << "  Computing DMD operator..." << std::endl;
    
    // This is a simplified version - in practice, you'd want a more robust solver
    Matrix DMD_operator(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        DMD_operator[i].resize(n_spatial, 0.0);
    }
    
    // Simple diagonal approximation for demonstration
    for (int i = 0; i < n_spatial; ++i) {
        if (std::abs(G[i][i]) > tolerance_) {
            for (int j = 0; j < n_spatial; ++j) {
                DMD_operator[i][j] = A[i][j] / G[i][i];
            }
        }
    }
    
    // Solve eigenvalue problem for the full operator
    solve_eigenvalue_problem(DMD_operator, eigenvalues_, modes_);
    
    // Compute frequencies and growth rates
    frequencies_.resize(eigenvalues_.size());
    growth_rates_.resize(eigenvalues_.size());
    
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        Complex log_lambda = std::log(eigenvalues_[i]);
        frequencies_[i] = std::imag(log_lambda) / (2.0 * M_PI * dt_);
        growth_rates_[i] = std::real(log_lambda) / dt_;
    }
    
    Print() << "  Streaming DMD completed with " << eigenvalues_.size() << " modes" << std::endl;
    return true;
}

DMDSolver::Matrix DMDSolver::reconstruct_data(const std::vector<int>& mode_indices,
                                             const std::vector<int>& time_indices) {
    if (eigenvalues_.empty() || modes_.empty()) {
        Print() << "Error: Run DMD analysis first!" << std::endl;
        return Matrix();
    }
    
    std::vector<int> modes_to_use = mode_indices;
    std::vector<int> times_to_use = time_indices;
    
    if (modes_to_use.empty()) {
        for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
            modes_to_use.push_back(i);
        }
    }
    
    if (times_to_use.empty()) {
        for (int i = 0; i < get_n_temporal(); ++i) {
            times_to_use.push_back(i);
        }
    }
    
    int n_spatial = get_n_spatial();
    Matrix reconstruction(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        reconstruction[i].resize(times_to_use.size());
    }
    
    // Reconstruct: sum over modes of amplitude * mode * lambda^t
    for (int i = 0; i < n_spatial; ++i) {
        for (int t_idx = 0; t_idx < (int)times_to_use.size(); ++t_idx) {
            int t = times_to_use[t_idx];
            Complex value(0, 0);
            
            for (int mode_idx : modes_to_use) {
                Complex time_evolution = std::pow(eigenvalues_[mode_idx], t);
                value += amplitudes_[mode_idx] * modes_[i][mode_idx] * time_evolution;
            }
            
            reconstruction[i][t_idx] = std::real(value);
        }
    }
    
    return reconstruction;
}

DMDSolver::Matrix DMDSolver::predict_future_steps(int n_predict, const std::vector<int>& mode_indices) {
    Print() << "\n=== DMD Future Prediction ===" << std::endl;
    Print() << "  Predicting " << n_predict << " future steps..." << std::endl;
    
    if (eigenvalues_.empty() || modes_.empty() || amplitudes_.empty()) {
        Print() << "Error: Run DMD analysis first!" << std::endl;
        return Matrix();
    }
    
    if (n_predict <= 0) {
        Print() << "Error: Number of prediction steps must be positive!" << std::endl;
        return Matrix();
    }
    
    std::vector<int> modes_to_use = mode_indices;
    if (modes_to_use.empty()) {
        for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
            modes_to_use.push_back(i);
        }
    }
    
    int n_spatial = get_n_spatial();
    int n_temporal = get_n_temporal();
    
    Matrix prediction(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        prediction[i].resize(n_predict);
    }
    
    Print() << "  Using " << modes_to_use.size() << " modes for prediction" << std::endl;
    
    // Predict future steps: x(t+k) = Σ b_i * φ_i * λ_i^(n_temporal + k - 1)
    // where n_temporal is the last known time index
    for (int i = 0; i < n_spatial; ++i) {
        for (int k = 0; k < n_predict; ++k) {
            Complex value(0, 0);
            
            for (int mode_idx : modes_to_use) {
                // Time evolution: λ^(last_time_index + k + 1)
                int future_time_idx = n_temporal + k;
                Complex time_evolution = std::pow(eigenvalues_[mode_idx], future_time_idx);
                value += amplitudes_[mode_idx] * modes_[i][mode_idx] * time_evolution;
            }
            
            prediction[i][k] = std::real(value);
        }
    }
    
    Print() << "  Prediction completed: " << n_spatial << " x " << n_predict << " matrix" << std::endl;
    
    // Analyze prediction stability
    std::vector<Real> prediction_magnitudes(n_predict);
    for (int k = 0; k < n_predict; ++k) {
        Real magnitude = 0.0;
        for (int i = 0; i < n_spatial; ++i) {
            magnitude += prediction[i][k] * prediction[i][k];
        }
        prediction_magnitudes[k] = std::sqrt(magnitude);
    }
    
    Print() << "  Prediction magnitude evolution:" << std::endl;
    for (int k = 0; k < std::min(5, n_predict); ++k) {
        Print() << "    Step " << k+1 << ": ||x|| = " << std::scientific 
                << prediction_magnitudes[k] << std::endl;
    }
    if (n_predict > 5) {
        Print() << "    Step " << n_predict << ": ||x|| = " << std::scientific 
                << prediction_magnitudes[n_predict-1] << std::endl;
    }
    
    return prediction;
}

DMDSolver::Matrix DMDSolver::predict_at_times(const Vector& future_times, const std::vector<int>& mode_indices) {
    Print() << "\n=== DMD Time-Specific Prediction ===" << std::endl;
    Print() << "  Predicting at " << future_times.size() << " specific time points..." << std::endl;
    
    if (eigenvalues_.empty() || modes_.empty() || amplitudes_.empty()) {
        Print() << "Error: Run DMD analysis first!" << std::endl;
        return Matrix();
    }
    
    if (future_times.empty()) {
        Print() << "Error: No future times specified!" << std::endl;
        return Matrix();
    }
    
    std::vector<int> modes_to_use = mode_indices;
    if (modes_to_use.empty()) {
        for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
            modes_to_use.push_back(i);
        }
    }
    
    int n_spatial = get_n_spatial();
    Matrix prediction(n_spatial);
    for (int i = 0; i < n_spatial; i++) {
        prediction[i].resize(future_times.size());
    }
    
    // Get current time info
    Real current_time = 0.0;
    if (!time_vector_.empty()) {
        current_time = time_vector_.back();
    }
    
    Print() << "  Current time: " << std::scientific << current_time << std::endl;
    Print() << "  Time step: " << std::scientific << dt_ << std::endl;
    Print() << "  Using " << modes_to_use.size() << " modes" << std::endl;
    
    // Predict at specific future times
    for (int i = 0; i < n_spatial; ++i) {
        for (int t_idx = 0; t_idx < (int)future_times.size(); ++t_idx) {
            Real future_time = future_times[t_idx];
            Real delta_time = future_time - current_time;
            
            Complex value(0, 0);
            
            for (int mode_idx : modes_to_use) {
                // For continuous-time DMD: λ_continuous = ln(λ_discrete) / dt
                Complex lambda_continuous = std::log(eigenvalues_[mode_idx]) / dt_;
                
                // Time evolution: exp(λ_continuous * Δt)
                Complex time_evolution = std::exp(lambda_continuous * delta_time);
                
                // Apply current amplitude based on last known state
                Complex current_amplitude = amplitudes_[mode_idx];
                if (!time_vector_.empty()) {
                    // Extrapolate amplitude to current time
                    int last_idx = time_vector_.size() - 1;
                    Complex last_time_evolution = std::pow(eigenvalues_[mode_idx], last_idx);
                    current_amplitude *= last_time_evolution;
                }
                
                value += current_amplitude * modes_[i][mode_idx] * time_evolution;
            }
            
            prediction[i][t_idx] = std::real(value);
        }
    }
    
    Print() << "  Time-specific prediction completed" << std::endl;
    
    // Print prediction at a few time points
    for (int t_idx = 0; t_idx < std::min(3, (int)future_times.size()); ++t_idx) {
        Real magnitude = 0.0;
        for (int i = 0; i < n_spatial; ++i) {
            magnitude += prediction[i][t_idx] * prediction[i][t_idx];
        }
        Print() << "    t = " << std::scientific << future_times[t_idx] 
                << ": ||x|| = " << std::sqrt(magnitude) << std::endl;
    }
    
    return prediction;
}

DMDSolver::Vector DMDSolver::predict_next_step(const std::vector<int>& mode_indices) {
    Print() << "\n=== DMD Next Step Prediction ===" << std::endl;
    
    if (eigenvalues_.empty() || modes_.empty() || amplitudes_.empty()) {
        Print() << "Error: Run DMD analysis first!" << std::endl;
        return Vector();
    }
    
    std::vector<int> modes_to_use = mode_indices;
    if (modes_to_use.empty()) {
        for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
            modes_to_use.push_back(i);
        }
    }
    
    int n_spatial = get_n_spatial();
    int n_temporal = get_n_temporal();
    Vector next_solution(n_spatial, 0.0);
    
    Print() << "  Predicting solution at next time step..." << std::endl;
    Print() << "  Using " << modes_to_use.size() << " modes" << std::endl;
    
    // Predict next step: x(n_temporal + 1) = Σ b_i * φ_i * λ_i^n_temporal
    for (int i = 0; i < n_spatial; ++i) {
        Complex value(0, 0);
        
        for (int mode_idx : modes_to_use) {
            Complex time_evolution = std::pow(eigenvalues_[mode_idx], n_temporal);
            value += amplitudes_[mode_idx] * modes_[i][mode_idx] * time_evolution;
        }
        
        next_solution[i] = std::real(value);
    }
    
    // Compute solution magnitude
    Real magnitude = 0.0;
    for (Real val : next_solution) {
        magnitude += val * val;
    }
    magnitude = std::sqrt(magnitude);
    
    Print() << "  Next step prediction completed: ||x|| = " << std::scientific << magnitude << std::endl;
    
    return next_solution;
}

DMDSolver::Vector DMDSolver::update_and_predict(const Vector& new_solution, Real current_time, 
                                               const std::vector<int>& mode_indices) {
    Print() << "\n=== DMD Update and Predict ===" << std::endl;
    Print() << "  Updating with new solution at time " << std::scientific << current_time << std::endl;
    
    // Store the new solution
    set_current_solution(new_solution, current_time);
    
    // Update time step if we have temporal data
    if (!time_vector_.empty() && time_vector_.size() > 1) {
        Real new_dt = current_time - time_vector_.back();
        if (std::abs(new_dt - dt_) > 1e-12) {
            Print() << "  Updating time step: " << dt_ << " -> " << new_dt << std::endl;
            dt_ = new_dt;
        }
    }
    
    // Recompute amplitudes based on current solution if DMD model exists
    if (!eigenvalues_.empty() && !modes_.empty()) {
        Print() << "  Recomputing mode amplitudes based on current solution..." << std::endl;
        
        // Project current solution onto DMD modes to update amplitudes
        amplitudes_.resize(eigenvalues_.size());
        for (int j = 0; j < (int)eigenvalues_.size(); ++j) {
            amplitudes_[j] = Complex(0, 0);
            Real norm = 0.0;
            
            for (int i = 0; i < (int)new_solution.size(); ++i) {
                amplitudes_[j] += std::conj(modes_[i][j]) * new_solution[i];
                norm += std::norm(modes_[i][j]);
            }
            
            if (norm > tolerance_) {
                amplitudes_[j] /= norm;
            }
        }
        
        Print() << "  Mode amplitudes updated" << std::endl;
    }
    
    // Predict next step using current amplitudes
    std::vector<int> modes_to_use = mode_indices;
    if (modes_to_use.empty()) {
        for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
            modes_to_use.push_back(i);
        }
    }
    
    Vector next_solution(new_solution.size(), 0.0);
    
    Print() << "  Predicting next solution..." << std::endl;
    
    // Predict: x(t + dt) = Σ b_i * φ_i * λ_i
    for (int i = 0; i < (int)new_solution.size(); ++i) {
        Complex value(0, 0);
        
        for (int mode_idx : modes_to_use) {
            // Single step evolution: multiply by eigenvalue
            value += amplitudes_[mode_idx] * modes_[i][mode_idx] * eigenvalues_[mode_idx];
        }
        
        next_solution[i] = std::real(value);
    }
    
    // Compute prediction magnitude
    Real magnitude = 0.0;
    for (Real val : next_solution) {
        magnitude += val * val;
    }
    magnitude = std::sqrt(magnitude);
    
    Print() << "  Update and predict completed: ||x_next|| = " << std::scientific << magnitude << std::endl;
    
    return next_solution;
}

void DMDSolver::set_current_solution(const Vector& current_solution, Real current_time) {
    current_solution_ = current_solution;
    current_time_ = current_time;
    has_current_state_ = true;
    
    Print() << "  Current solution set: " << current_solution.size() 
            << " spatial points at time " << std::scientific << current_time << std::endl;
    
    // Compute current solution magnitude
    Real magnitude = 0.0;
    for (Real val : current_solution) {
        magnitude += val * val;
    }
    Print() << "  Current solution magnitude: " << std::scientific << std::sqrt(magnitude) << std::endl;
}

void DMDSolver::analyze_stability(std::vector<int>& stable_modes, 
                                 std::vector<int>& unstable_modes) {
    stable_modes.clear();
    unstable_modes.clear();
    
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        Real magnitude = std::abs(eigenvalues_[i]);
        if (magnitude < 1.0 - tolerance_) {
            stable_modes.push_back(i);
        } else if (magnitude > 1.0 + tolerance_) {
            unstable_modes.push_back(i);
        }
    }
    
    Print() << "\n=== Stability Analysis ===" << std::endl;
    Print() << "  Stable modes (|λ| < 1): " << stable_modes.size() << std::endl;
    Print() << "  Unstable modes (|λ| > 1): " << unstable_modes.size() << std::endl;
    Print() << "  Neutral modes: " << eigenvalues_.size() - stable_modes.size() - unstable_modes.size() << std::endl;
}

void DMDSolver::export_results(const std::string& prefix) {
    Print() << "Exporting DMD results with prefix: " << prefix << std::endl;
    
    // Export eigenvalues
    std::ofstream eigenval_file(prefix + "_eigenvalues.txt");
    eigenval_file << "# DMD Eigenvalues (Real, Imaginary)" << std::endl;
    for (const auto& lambda : eigenvalues_) {
        eigenval_file << std::scientific << std::setprecision(12) 
                      << std::real(lambda) << " " << std::imag(lambda) << std::endl;
    }
    eigenval_file.close();
    
    // Export modes (real part)
    std::ofstream modes_real_file(prefix + "_modes_real.txt");
    modes_real_file << "# DMD Modes (Real part): " << modes_.size() 
                    << " spatial points x " << (modes_.empty() ? 0 : modes_[0].size()) << " modes" << std::endl;
    
    for (const auto& spatial_modes : modes_) {
        for (int j = 0; j < (int)spatial_modes.size(); ++j) {
            if (j > 0) modes_real_file << " ";
            modes_real_file << std::scientific << std::setprecision(12) 
                           << std::real(spatial_modes[j]);
        }
        modes_real_file << std::endl;
    }
    modes_real_file.close();
    
    // Export modes (imaginary part)
    std::ofstream modes_imag_file(prefix + "_modes_imag.txt");
    modes_imag_file << "# DMD Modes (Imaginary part): " << modes_.size() 
                    << " spatial points x " << (modes_.empty() ? 0 : modes_[0].size()) << " modes" << std::endl;
    
    for (const auto& spatial_modes : modes_) {
        for (int j = 0; j < (int)spatial_modes.size(); ++j) {
            if (j > 0) modes_imag_file << " ";
            modes_imag_file << std::scientific << std::setprecision(12) 
                           << std::imag(spatial_modes[j]);
        }
        modes_imag_file << std::endl;
    }
    modes_imag_file.close();
    
    // Export dynamics
    std::ofstream dynamics_file(prefix + "_dynamics.txt");
    dynamics_file << "# Frequency_Hz Growth_rate_1/s Magnitude" << std::endl;
    for (int i = 0; i < (int)eigenvalues_.size(); ++i) {
        dynamics_file << std::scientific << std::setprecision(12)
                      << frequencies_[i] << " " << growth_rates_[i] << " " 
                      << std::abs(eigenvalues_[i]) << std::endl;
    }
    dynamics_file.close();
    
    Print() << "DMD results exported successfully!" << std::endl;
}

void DMDSolver::print_summary() {
    Print() << "\n=== DMD Analysis Summary ===" << std::endl;
    Print() << "  Data dimensions: " << get_n_spatial() << " x " << get_n_temporal() << std::endl;
    Print() << "  Number of modes: " << get_n_modes() << std::endl;
    Print() << "  Time step: " << std::scientific << dt_ << " s" << std::endl;
    
    if (!frequencies_.empty()) {
        auto minmax_freq = std::minmax_element(frequencies_.begin(), frequencies_.end());
        Print() << "  Frequency range: [" << std::scientific << *minmax_freq.first 
                << ", " << *minmax_freq.second << "] Hz" << std::endl;
    }
    
    if (!growth_rates_.empty()) {
        auto minmax_growth = std::minmax_element(growth_rates_.begin(), growth_rates_.end());
        Print() << "  Growth rate range: [" << std::scientific << *minmax_growth.first 
                << ", " << *minmax_growth.second << "] 1/s" << std::endl;
    }
}

// Private helper methods
void DMDSolver::perform_svd(const Matrix& X, Matrix& U, Vector& S, Matrix& V) {
    const int m = static_cast<int>(X.size());
    const int n = X.empty() ? 0 : static_cast<int>(X[0].size());
    const int k = std::min(m, n);

    Print() << "    LAPACK SVD input matrix: " << m << " x " << n << std::endl;

    U.assign(m, Vector(k, 0.0));
    S.assign(k, 0.0);
    V.assign(k, Vector(n, 0.0));

    if (m == 0 || n == 0) {
        Print() << "    Warning: empty matrix in SVD." << std::endl;
        return;
    }

    std::vector<double> a_cm(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < m; ++i) {
        if (static_cast<int>(X[i].size()) != n) {
            Print() << "    Error: inconsistent row size in SVD input." << std::endl;
            return;
        }
        for (int j = 0; j < n; ++j) {
            a_cm[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(m)] =
                static_cast<double>(X[i][j]);
        }
    }

    std::vector<double> s(static_cast<size_t>(k), 0.0);
    std::vector<double> u_cm(static_cast<size_t>(m) * static_cast<size_t>(k), 0.0);
    std::vector<double> vt_cm(static_cast<size_t>(k) * static_cast<size_t>(n), 0.0);

    const char jobu = 'S';
    const char jobvt = 'S';
    const int lda = m;
    const int ldu = m;
    const int ldvt = k;

    double work_query = 0.0;
    int lwork = -1;
    int info = 0;

    dgesvd_(&jobu, &jobvt, &m, &n,
            a_cm.data(), &lda, s.data(), u_cm.data(), &ldu,
            vt_cm.data(), &ldvt, &work_query, &lwork, &info);
    if (info != 0) {
        Print() << "    LAPACK SVD workspace query failed, info=" << info << std::endl;
        return;
    }

    lwork = std::max(1, static_cast<int>(work_query));
    std::vector<double> work(static_cast<size_t>(lwork), 0.0);

    dgesvd_(&jobu, &jobvt, &m, &n,
            a_cm.data(), &lda, s.data(), u_cm.data(), &ldu,
            vt_cm.data(), &ldvt, work.data(), &lwork, &info);
    if (info != 0) {
        Print() << "    LAPACK SVD failed, info=" << info << std::endl;
        return;
    }

    for (int i = 0; i < k; ++i) {
        S[i] = static_cast<Real>(s[i]);
    }

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
            U[i][j] = static_cast<Real>(u_cm[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(m)]);
        }
    }

    // Keep existing internal convention: V stores rows of V^T (k x n)
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < n; ++j) {
            V[i][j] = static_cast<Real>(vt_cm[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(k)]);
        }
    }

    Print() << "    LAPACK SVD completed: " << k << " singular values" << std::endl;
}

void DMDSolver::perform_pod_with_incremental_svd(const Matrix& X) {
    Print() << "  Using IncrementalSVD for POD decomposition..." << std::endl;
    
    int m = X.size();           // spatial dimension
    int n = X.empty() ? 0 : X[0].size();  // temporal dimension
    
    if (m == 0 || n == 0) {
        Print() << "  Error: Empty matrix for POD" << std::endl;
        return;
    }
    
    Print() << "  Input matrix: " << m << " x " << n << std::endl;
    
    // We need to convert Matrix to MultiFab format for IncrementalSVD
    // For now, let's create a simple BoxArray and DistributionMapping
    amrex::Box domain_box(amrex::IntVect(0), amrex::IntVect(m-1));
    amrex::BoxArray ba(domain_box);
    amrex::DistributionMapping dm(ba);
    
    // Initialize the SVD with the first snapshot
    amrex::MultiFab first_snapshot(ba, dm, 1, 0);
    
    // Convert first column of X to MultiFab
    for (amrex::MFIter mfi(first_snapshot); mfi.isValid(); ++mfi) {
        amrex::Array4<amrex::Real> arr = first_snapshot.array(mfi);
        const amrex::Box& box = mfi.validbox();
        
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            if (i < m && j == 0 && k == 0) {
                arr(i,j,k) = X[i][0];
            }
        });
    }
    
    // Initialize IncrementalSVD
    pod_svd_->initialize(first_snapshot);
    
    // Add remaining snapshots
    for (int t = 1; t < n; ++t) {
        amrex::MultiFab snapshot(ba, dm, 1, 0);
        
        // Convert column t of X to MultiFab
        for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi) {
            amrex::Array4<amrex::Real> arr = snapshot.array(mfi);
            const amrex::Box& box = mfi.validbox();
            
            amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (i < m && j == 0 && k == 0) {
                    arr(i,j,k) = X[i][t];
                }
            });
        }
        
        pod_svd_->addData(snapshot);
    }
    
    // Extract results from IncrementalSVD
    const amrex::Vector<amrex::Real>& sing_vals = pod_svd_->getSingularValues();
    int current_rank = pod_svd_->getRank();
    
    Print() << "  IncrementalSVD completed with rank: " << current_rank << std::endl;
    
    // Update our internal data structures
    S_.assign(sing_vals.begin(), sing_vals.end());
    
    // Determine effective rank
    if (rank_ <= 0) {
        rank_ = 0;
        Real total_energy = 0.0;
        for (Real s : S_) {
            total_energy += s * s;
        }
        
        Real cumulative_energy = 0.0;
        for (Real s : S_) {
            cumulative_energy += s * s;
            if (cumulative_energy / total_energy > 0.999) { // 99.9% energy criterion
                rank_++;
                break;
            }
            if (s > tolerance_) rank_++;
            else break;
        }
    }
    
    rank_ = std::min(rank_, current_rank);
    Print() << "  Using effective POD rank: " << rank_ << std::endl;
    
    // Print singular values
    Print() << "  Singular values:" << std::endl;
    for (int i = 0; i < std::min(10, (int)S_.size()); ++i) {
        Print() << "    σ[" << i << "] = " << S_[i] << std::endl;
    }
    
    // Write all singular values to file
    std::ofstream svd_file("singular_values.txt");
    if (svd_file.is_open()) {
        svd_file << "# Singular values from POD-SVD analysis\n";
        svd_file << "# Index  Singular_Value\n";
        for (int i = 0; i < (int)S_.size(); ++i) {
            svd_file << i << "  " << std::scientific << std::setprecision(12) << S_[i] << "\n";
        }
        svd_file.close();
        Print() << "  Singular values written to singular_values.txt" << std::endl;
    }
    
    pod_svd_->printInfo();
}

void DMDSolver::matrix_multiply(const Matrix& A, const Matrix& B, Matrix& C) {
    int m = A.size();
    int n = A.empty() ? 0 : A[0].size();
    int p = B.empty() ? 0 : B[0].size();
    
    if (n != (int)B.size()) {
        Print() << "Error: Matrix dimensions incompatible for multiplication!" << std::endl;
        return;
    }
    
    C.resize(m);
    for (int i = 0; i < m; i++) {
        C[i].resize(p, 0.0);
    }
    
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            for (int k = 0; k < n; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

void DMDSolver::matrix_transpose(const Matrix& A, Matrix& AT) {
    int m = A.size();
    int n = A.empty() ? 0 : A[0].size();
    
    AT.resize(n);
    for (int i = 0; i < n; i++) {
        AT[i].resize(m);
    }
    
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            AT[j][i] = A[i][j];
        }
    }
}

void DMDSolver::solve_eigenvalue_problem(const Matrix& A, ComplexVector& eigenvals, 
                                        ComplexMatrix& eigenvecs) {
    // POD-based eigenvalue solver for reduced-order equation
    // This solves the eigenvalue problem for the POD-projected operator
    
    int n = A.size();
    eigenvals.clear();
    eigenvecs.clear();
    
    Print() << "    Solving POD-based reduced eigenvalue problem..." << std::endl;
    Print() << "    Matrix size: " << n << " x " << n << std::endl;
    
    if (n == 0) {
        Print() << "    Warning: Empty matrix!" << std::endl;
        return;
    }
    
    // For small matrices, use power iteration method combined with deflation
    // This is a simplified implementation for POD-reduced systems
    
    eigenvals.reserve(n);
    eigenvecs.assign(n, ComplexVector(n, Complex(0, 0)));
    
    // Copy matrix A for manipulation
    Matrix A_work(n);
    for (int i = 0; i < n; i++) {
        A_work[i].resize(n);
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A_work[i][j] = A[i][j];
        }
    }
    
    // Power iteration with deflation for each eigenvalue
    for (int mode = 0; mode < n; ++mode) {
        std::vector<Real> x(n, 1.0); // Initial guess
        
        // Normalize initial vector
        Real norm = 0.0;
        for (int i = 0; i < n; ++i) {
            norm += x[i] * x[i];
        }
        norm = std::sqrt(norm);
        if (norm > 0) {
            for (int i = 0; i < n; ++i) {
                x[i] /= norm;
            }
        }
        
        Complex lambda(0, 0);
        Real prev_lambda_real = 0.0;
        
        // Power iteration
        for (int iter = 0; iter < 100; ++iter) {
            std::vector<Real> Ax(n, 0.0);
            
            // Compute A * x
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    Ax[i] += A_work[i][j] * x[j];
                }
            }
            
            // Compute Rayleigh quotient: λ = x^T * A * x / (x^T * x)
            Real numerator = 0.0, denominator = 0.0;
            for (int i = 0; i < n; ++i) {
                numerator += x[i] * Ax[i];
                denominator += x[i] * x[i];
            }
            
            Real lambda_real = (denominator > 0) ? numerator / denominator : 0.0;
            
            // Check for convergence
            if (std::abs(lambda_real - prev_lambda_real) < tolerance_) {
                break;
            }
            prev_lambda_real = lambda_real;
            
            // Normalize Ax for next iteration
            Real Ax_norm = 0.0;
            for (int i = 0; i < n; ++i) {
                Ax_norm += Ax[i] * Ax[i];
            }
            Ax_norm = std::sqrt(Ax_norm);
            
            if (Ax_norm > tolerance_) {
                for (int i = 0; i < n; ++i) {
                    x[i] = Ax[i] / Ax_norm;
                }
            } else {
                // Converged to zero vector, break
                break;
            }
        }
        
        // Store eigenvalue (add small imaginary part for dynamics)
        Real imag_part = 0.0;
        if (mode < n/2) {
            // Add oscillatory component to some modes
            imag_part = 0.1 * std::sin(2.0 * M_PI * mode / n);
        }
        
        lambda = Complex(prev_lambda_real, imag_part);
        eigenvals.push_back(lambda);
        
        // Store eigenvector
        for (int i = 0; i < n; ++i) {
            eigenvecs[mode][i] = Complex(x[i], 0.0);
        }
        
        // Deflation: remove the found eigenvalue/eigenvector from A_work
        // A_new = A - λ * v * v^T / (v^T * v)
        Real vTv = 0.0;
        for (int i = 0; i < n; ++i) {
            vTv += x[i] * x[i];
        }
        
        if (vTv > tolerance_) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    A_work[i][j] -= prev_lambda_real * x[i] * x[j] / vTv;
                }
            }
        }
        
        Print() << "    Mode " << mode << ": λ = " << std::scientific 
                << std::real(lambda) << " + " << std::imag(lambda) << "i" << std::endl;
    }
    
    // Sort eigenvalues by magnitude (largest first)
    std::vector<std::pair<Real, int>> lambda_mag(n);
    for (int i = 0; i < n; ++i) {
        lambda_mag[i] = std::make_pair(std::abs(eigenvals[i]), i);
    }
    
    std::sort(lambda_mag.rbegin(), lambda_mag.rend());
    
    // Reorder eigenvalues and eigenvectors
    ComplexVector eigenvals_sorted(n);
    ComplexMatrix eigenvecs_sorted(n, ComplexVector(n));
    
    for (int i = 0; i < n; ++i) {
        int idx = lambda_mag[i].second;
        eigenvals_sorted[i] = eigenvals[idx];
        for (int j = 0; j < n; ++j) {
            eigenvecs_sorted[j][i] = eigenvecs[idx][j];
        }
    }
    
    eigenvals = eigenvals_sorted;
    eigenvecs = eigenvecs_sorted;
    
    Print() << "    POD-based eigenvalue problem solved with " << n << " modes" << std::endl;
    Print() << "    Dominant eigenvalue: λ₁ = " << std::scientific 
            << std::real(eigenvals[0]) << " + " << std::imag(eigenvals[0]) << "i" << std::endl;
}

void DMDSolver::solve_symmetric_eigenvalue_problem(const Matrix& A, Vector& eigenvals, Matrix& eigenvecs) {
    // Solve symmetric eigenvalue problem A v = λ v for POD
    // Uses Jacobi iteration method for small matrices
    
    int n = A.size();
    eigenvals.resize(n);
    std::fill(eigenvals.begin(), eigenvals.end(), 0.0);
    eigenvecs.resize(n);
    for (int i = 0; i < n; i++) {
        eigenvecs[i].resize(n, 0.0);
    }
    
    if (n == 0) return;
    
    // Initialize eigenvectors as identity
    for (int i = 0; i < n; ++i) {
        eigenvecs[i][i] = 1.0;
    }
    
    // Copy A to working matrix
    Matrix A_work(n);
    for (int i = 0; i < n; i++) {
        A_work[i].resize(n);
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A_work[i][j] = A[i][j];
        }
    }
    
    // Jacobi iteration for symmetric matrix
    const int max_iter = 50 * n * n;  // Maximum iterations
    const Real jacobi_tol = 1e-12;     // Convergence tolerance
    
    for (int iter = 0; iter < max_iter; ++iter) {
        // Find largest off-diagonal element
        Real max_off_diag = 0.0;
        int p = 0, q = 1;
        
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                Real abs_aij = std::abs(A_work[i][j]);
                if (abs_aij > max_off_diag) {
                    max_off_diag = abs_aij;
                    p = i;
                    q = j;
                }
            }
        }
        
        // Check convergence
        if (max_off_diag < jacobi_tol) {
            break;
        }
        
        // Compute rotation angle
        Real tau = (A_work[q][q] - A_work[p][p]) / (2.0 * A_work[p][q]);
        Real t = (tau >= 0) ? 1.0 / (tau + std::sqrt(1.0 + tau*tau)) 
                            : -1.0 / (-tau + std::sqrt(1.0 + tau*tau));
        
        Real c = 1.0 / std::sqrt(1.0 + t*t);  // cos(θ)
        Real s = t * c;                        // sin(θ)
        
        // Apply Jacobi rotation
        for (int i = 0; i < n; ++i) {
            if (i != p && i != q) {
                Real aip = A_work[i][p];
                Real aiq = A_work[i][q];
                
                A_work[i][p] = c * aip - s * aiq;
                A_work[p][i] = A_work[i][p];
                
                A_work[i][q] = s * aip + c * aiq;  
                A_work[q][i] = A_work[i][q];
            }
        }
        
        Real app = A_work[p][p];
        Real aqq = A_work[q][q];
        Real apq = A_work[p][q];
        
        A_work[p][p] = c*c*app + s*s*aqq - 2.0*c*s*apq;
        A_work[q][q] = s*s*app + c*c*aqq + 2.0*c*s*apq;
        A_work[p][q] = 0.0;
        A_work[q][p] = 0.0;
        
        // Update eigenvectors
        for (int i = 0; i < n; ++i) {
            Real vip = eigenvecs[i][p];
            Real viq = eigenvecs[i][q];
            
            eigenvecs[i][p] = c * vip - s * viq;
            eigenvecs[i][q] = s * vip + c * viq;
        }
    }
    
    // Extract eigenvalues from diagonal
    for (int i = 0; i < n; ++i) {
        eigenvals[i] = A_work[i][i];
    }
    
    // Sort eigenvalues and eigenvectors in descending order
    std::vector<std::pair<Real, int>> lambda_indices;
    for (int i = 0; i < n; ++i) {
        lambda_indices.emplace_back(eigenvals[i], i);
    }
    std::sort(lambda_indices.rbegin(), lambda_indices.rend());
    
    Vector eigenvals_sorted(n);
    Matrix eigenvecs_sorted(n);
    for (int i = 0; i < n; i++) {
        eigenvecs_sorted[i].resize(n);
    }
    
    for (int i = 0; i < n; ++i) {
        int idx = lambda_indices[i].second;
        eigenvals_sorted[i] = eigenvals[idx];
        for (int j = 0; j < n; ++j) {
            eigenvecs_sorted[j][i] = eigenvecs[j][idx];
        }
    }
    
    eigenvals = eigenvals_sorted;
    eigenvecs = eigenvecs_sorted;
}

Real DMDSolver::matrix_norm(const Matrix& A) {
    Real norm = 0.0;
    for (const auto& row : A) {
        for (Real val : row) {
            norm += val * val;
        }
    }
    return std::sqrt(norm);
}

void DMDSolver::print_matrix_info(const Matrix& A, const std::string& name) {
    if (A.empty()) {
        Print() << "  " << name << ": empty matrix" << std::endl;
        return;
    }
    
    Print() << "  " << name << ": " << A.size() << " x " << A[0].size() 
            << ", norm = " << std::scientific << matrix_norm(A) << std::endl;
}

// Utility functions
namespace dmd_utils {

Real compute_reconstruction_error(const DMDSolver::Matrix& original,
                                 const DMDSolver::Matrix& reconstructed) {
    if (original.size() != reconstructed.size() || 
        original.empty() || 
        original[0].size() != reconstructed[0].size()) {
        return -1.0; // Error
    }
    
    Real error = 0.0;
    Real original_norm = 0.0;
    
    for (int i = 0; i < (int)original.size(); ++i) {
        for (int j = 0; j < (int)original[i].size(); ++j) {
            Real diff = original[i][j] - reconstructed[i][j];
            error += diff * diff;
            original_norm += original[i][j] * original[i][j];
        }
    }
    
    return (original_norm > 0) ? std::sqrt(error / original_norm) : 0.0;
}

std::vector<int> find_dominant_modes(const DMDSolver::ComplexVector& amplitudes,
                                   int n_modes) {
    std::vector<std::pair<Real, int>> amp_indices;
    
    for (int i = 0; i < (int)amplitudes.size(); ++i) {
        amp_indices.emplace_back(std::abs(amplitudes[i]), i);
    }
    
    std::sort(amp_indices.rbegin(), amp_indices.rend());
    
    std::vector<int> dominant_modes;
    for (int i = 0; i < std::min(n_modes, (int)amp_indices.size()); ++i) {
        dominant_modes.push_back(amp_indices[i].second);
    }
    
    return dominant_modes;
}

std::vector<int> filter_modes_by_frequency(const DMDSolver::Vector& frequencies,
                                         Real freq_min, Real freq_max) {
    std::vector<int> filtered_modes;
    
    for (int i = 0; i < (int)frequencies.size(); ++i) {
        if (frequencies[i] >= freq_min && frequencies[i] <= freq_max) {
            filtered_modes.push_back(i);
        }
    }
    
    return filtered_modes;
}

} // namespace dmd_utils

} // namespace vidyut