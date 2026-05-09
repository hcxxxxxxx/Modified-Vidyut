#include "IncrementalSVD.H"
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Loop.H>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <iostream>

// LAPACK declarations
extern "C" {
    void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
                 double* a, const int* lda, double* s, double* u, const int* ldu,
                 double* vt, const int* ldvt, double* work, const int* lwork, int* info);
}

IncrementalSVD::IncrementalSVD(int max_rank_, Real tolerance_)
    : max_rank(max_rank_), tolerance(tolerance_), current_rank(0), 
      data_count(0), data_size(0), data_scale_factor(1.0)
{
    amrex::Print() << "*** INCREMENTAL SVD CONSTRUCTOR CALLED ***" << std::endl;
    amrex::Print() << "Initializing Incremental SVD with max_rank=" 
                   << max_rank << ", tolerance=" << tolerance << std::endl;
}

void IncrementalSVD::initialize(const MultiFab& data)
{
    amrex::Print() << "Initializing Incremental SVD with first data vector" << std::endl;
    
    // Store geometry information
    ba = data.boxArray();
    dm = data.DistributionMap();
    // data_size should be number of spatial points times number of components
    // Do NOT multiply by nGrowVect().sum() (that can be zero when no ghost cells)
    data_size = data.nComp() * ba.numPts();
    
    // Compute statistics for normalization
    Real min_val = data.min(0);
    Real max_val = data.max(0); 
    Real l2_norm = data.norm2();
    
    // Compute norm using our internal function to compare
    Real internal_norm = norm(data);
    
    amrex::Print() << "*** DATA NORMALIZATION ANALYSIS ***" << std::endl;
    amrex::Print() << "  Data min: " << std::scientific << min_val << std::endl;
    amrex::Print() << "  Data max: " << std::scientific << max_val << std::endl;
    amrex::Print() << "  Data L2 norm (MultiFab): " << std::scientific << l2_norm << std::endl;
    amrex::Print() << "  Data norm (internal): " << std::scientific << internal_norm << std::endl;
    amrex::Print() << "  Ratio (internal/MultiFab): " << std::scientific << internal_norm / ( (l2_norm==0.0) ? 1.0 : l2_norm ) << std::endl;
    amrex::Print() << "  Estimated scale factor (1/max): " << std::scientific << (max_val != 0.0 ? 1.0 / max_val : 0.0) << std::endl;
    amrex::Print() << "********************************" << std::endl;
    
    // Use moderate scaling to avoid numerical issues while preserving relative variations
    // Scale by the maximum absolute value to keep data in reasonable range
    Real data_scale_factor_candidate = std::max(std::abs(max_val), std::abs(min_val));
    
    // Ensure scale factor is reasonable (not too small or too large)
    if (data_scale_factor_candidate < 1.0) {
        data_scale_factor_candidate = 1.0;  // No scaling for small values
    } else if (data_scale_factor_candidate > 1e12) {
        data_scale_factor_candidate = 1e12;  // Cap at 1e12 for numerical stability
    }
    
    // Safety check: ensure we don't divide by zero or near-zero
    if (data_scale_factor_candidate <= std::numeric_limits<Real>::epsilon() * 1000.0) {
        amrex::Print() << "Warning: Scale factor is too small: " 
                       << data_scale_factor_candidate << ", using no scaling" << std::endl;
        data_scale_factor_candidate = 1.0;
    }
    
    if (data_scale_factor_candidate < tolerance) {
        amrex::Print() << "Warning: Data scale below tolerance: " 
                       << data_scale_factor_candidate << ", tolerance=" << tolerance << std::endl;
        amrex::Print() << "  initialize() returning early: data_scale_factor_candidate < tolerance\n";
        current_rank = 0;
        return;
    }
    
    // Create scaled data - divide by max absolute value to keep in reasonable range
    MultiFab scaled_data(ba, dm, data.nComp(), data.nGrowVect());
    MultiFab::Copy(scaled_data, data, 0, 0, data.nComp(), data.nGrowVect());
    scaled_data.mult(1.0 / data_scale_factor_candidate);
    
    // Store the scale factor for later reconstruction
    data_scale_factor = data_scale_factor_candidate;
    
    // Compute norm of scaled vector
    Real norm_val = norm(scaled_data);
    
    amrex::Print() << "*** SCALED DATA ANALYSIS ***" << std::endl;
    amrex::Print() << "  Scaled data norm: " << std::scientific << norm_val << std::endl;
    amrex::Print() << "  Scale factor: " << std::scientific << data_scale_factor << std::endl;
    amrex::Print() << "  Tolerance: " << std::scientific << tolerance << std::endl;
    amrex::Print() << "********************************" << std::endl;

    if (norm_val < tolerance) {
        amrex::Print() << "Warning: First data vector has very small scaled norm: " 
                       << norm_val << ", tolerance=" << tolerance << std::endl;
        amrex::Print() << "  initialize() returning early: norm_val < tolerance\n";
        current_rank = 0;
        return;
    }

    // Initialize U with normalized first vector
    U.resize(1);
    U[0].define(ba, dm, data.nComp(), data.nGrowVect());
    MultiFab::Copy(U[0], scaled_data, 0, 0, data.nComp(), data.nGrowVect());
    U[0].mult(1.0 / norm_val);

    // Initialize singular values (restore original scale)
    singular_values.resize(1);
    singular_values[0] = norm_val * data_scale_factor;  // Convert back to original scale

    // Initialize V
    V.resize(1);
    V[0].resize(1);
    V[0][0] = 1.0;

    // Now that initialization succeeded, set counters and rank
    data_count = 1;
    current_rank = 1;

    amrex::Print() << "Initialized with rank=" << current_rank 
                   << ", first singular value=" << singular_values[0] << std::endl;
}

void IncrementalSVD::addData(const MultiFab& new_data)
{
    if (current_rank == 0) {
        std::cout << "*** CALLING initialize() FOR FIRST DATA ***" << std::endl;
        std::cout.flush();
        initialize(new_data);
        return;
    }
    
    std::cout << "*** CALLING updateSVD() FOR NEW DATA ***" << std::endl;
    std::cout.flush();
    
    data_count++;
    updateSVD(new_data);
}

void IncrementalSVD::updateSVD(const MultiFab& new_column)
{
    amrex::Print() << "Updating SVD with new data vector (count=" << data_count << ")" << std::endl;
    amrex::Print() << "Current rank at start: " << current_rank << std::endl;
    amrex::Print() << "Data count at start: " << data_count << std::endl;
    amrex::Print() << "Data scale factor at start: " << data_scale_factor << std::endl;
    
    // CRITICAL FIX: Check if this is the first data vector
    if (current_rank == 0 && data_count == 0) {
        amrex::Print() << "*** FIRST DATA VECTOR - PERFORMING INITIALIZATION ***" << std::endl;
        
        // Set up basic parameters if not already set
        if (ba.empty()) {
            ba = new_column.boxArray();
            dm = new_column.DistributionMap();
            data_size = new_column.nComp() * ba.numPts();
        }
        
        // Calculate data scaling factor for numerical stability
        Real data_min = new_column.min(0);
        Real data_max = new_column.max(0);
        Real max_abs_val = std::max(std::abs(data_max), std::abs(data_min));
        
        if (max_abs_val > 1e3) {
            data_scale_factor = max_abs_val;
            amrex::Print() << "Setting data scale factor to: " << data_scale_factor << std::endl;
        } else {
            data_scale_factor = 1.0;
            amrex::Print() << "No scaling needed, using scale factor: " << data_scale_factor << std::endl;
        }
        
        // Initialize with first data vector using scaled data
        MultiFab scaled_first_data(ba, dm, new_column.nComp(), new_column.nGrowVect());
        MultiFab::Copy(scaled_first_data, new_column, 0, 0, new_column.nComp(), new_column.nGrowVect());
        scaled_first_data.mult(1.0 / data_scale_factor);
        
        Real norm_val = norm(scaled_first_data);
        amrex::Print() << "First vector scaled norm: " << norm_val << std::endl;
        
        // Initialize U with normalized first vector
        U.resize(1);
        U[0].define(ba, dm, new_column.nComp(), new_column.nGrowVect());
        MultiFab::Copy(U[0], scaled_first_data, 0, 0, new_column.nComp(), new_column.nGrowVect());
        U[0].mult(1.0 / norm_val);
        
        // Initialize singular values (restore original scale)
        singular_values.resize(1);
        singular_values[0] = norm_val * data_scale_factor;  // Convert back to original scale
        
        // Initialize V
        V.resize(1);
        V[0].resize(1);
        V[0][0] = 1.0;
        
        current_rank = 1;
        data_count = 1;
        
        amrex::Print() << "Initialized with rank=" << current_rank 
                       << ", first singular value=" << singular_values[0] << std::endl;
        
        // Output V matrix after initialization
        printVMatrix();
        return;
    }
    
    // Apply consistent data scaling using the same scaling factor from initialization
    MultiFab scaled_new_column(ba, dm, new_column.nComp(), new_column.nGrowVect());
    MultiFab::Copy(scaled_new_column, new_column, 0, 0, new_column.nComp(), new_column.nGrowVect());
    
    // Use the same scaling factor as initialization for consistency
    scaled_new_column.mult(1.0 / data_scale_factor);
    
    std::cout << "*** UPDATESVD SCALING DEBUG ***" << std::endl;
    std::cout << "Original data norm: " << norm(new_column) << std::endl;
    std::cout << "Scaled data norm: " << norm(scaled_new_column) << std::endl; 
    std::cout << "Scale factor: " << data_scale_factor << std::endl;
    std::cout << "*******************************" << std::endl;
    std::cout.flush();
    
    // Step 1: Orthogonalize new column against existing U basis  
    MultiFab orthog_vec(ba, dm, scaled_new_column.nComp(), scaled_new_column.nGrowVect());
    MultiFab::Copy(orthog_vec, scaled_new_column, 0, 0, scaled_new_column.nComp(), scaled_new_column.nGrowVect());
    
    Vector<Real> proj_coeffs(current_rank);
    Real residual_norm = orthogonalize(orthog_vec, proj_coeffs);
    
    amrex::Print() << "  Orthogonalization: residual_norm = " << residual_norm << std::endl;
    
    // Check if residual is significant
    bool add_new_basis = (residual_norm > tolerance && current_rank < max_rank);
    
    amrex::Print() << "  Residual norm: " << residual_norm << std::endl;
    amrex::Print() << "  Tolerance: " << tolerance << std::endl;
    amrex::Print() << "  Current rank: " << current_rank << std::endl;
    amrex::Print() << "  Max rank: " << max_rank << std::endl;
    amrex::Print() << "  Add new basis: " << (add_new_basis ? "true" : "false") << std::endl;
    
    if (!add_new_basis) {
        // 如果不添加新基向量，数据可以用现有基表示
        // 在这种情况下，我们不需要更新SVD分解，因为基空间没有改变
        amrex::Print() << "  Not adding new basis vector - data representable by existing basis" << std::endl;
        amrex::Print() << "  Projection coefficients: ";
        for (int i = 0; i < current_rank; ++i) {
            amrex::Print() << proj_coeffs[i] << " ";
        }
        amrex::Print() << std::endl;
        
        // 增加数据计数但不改变SVD分解
        data_count++;
        return;
    }
    
    int new_rank_size = current_rank + 1;
    
    amrex::Print() << "  New rank size will be: " << new_rank_size << std::endl;
    
    // Step 2: Build K matrix according to correct Brand algorithm
    // Brand算法的K矩阵应该是 (k+1) x (k+1) 矩阵：
    // K = [diag(S)  p]
    //     [0^T      r]
    // 其中S是当前奇异值向量，p是投影系数向量，r是残差范数
    Vector<Vector<Real>> K_matrix(new_rank_size);
    for (int i = 0; i < new_rank_size; ++i) {
        K_matrix[i].resize(new_rank_size, 0.0);
    }
    
    // 填充对角线元素（当前奇异值需要缩放到工作空间）
    for (int i = 0; i < current_rank; ++i) {
        // Use consistent scaling with data_scale_factor
        K_matrix[i][i] = singular_values[i] / data_scale_factor;  // Normalize to working scale
    }
    
    // 填充右上角（投影系数列向量p）
    // 投影系数放在第current_rank列的前current_rank个位置
    for (int i = 0; i < current_rank; ++i) {
        K_matrix[i][current_rank] = proj_coeffs[i];  // 第current_rank列
    }
    // 右下角是残差范数
    K_matrix[current_rank][current_rank] = residual_norm;
    // 左下角第current_rank行的前current_rank个元素保持为0（已初始化）
    amrex::Print() << "  Adding new basis vector to SVD" << std::endl;
    
    // 打印K矩阵的条件数用于调试
    Real k_max = 0.0, k_min = 1e30;
    for (int i = 0; i < new_rank_size; ++i) {
        for (int j = 0; j < new_rank_size; ++j) {
            if (std::abs(K_matrix[i][j]) > k_max) k_max = std::abs(K_matrix[i][j]);
            if (std::abs(K_matrix[i][j]) > 1e-12 && std::abs(K_matrix[i][j]) < k_min) k_min = std::abs(K_matrix[i][j]);
        }
    }
    amrex::Print() << "  K matrix condition estimate: max/min = " << k_max/k_min << std::endl;
    
    amrex::Print() << "  K matrix dimensions: " << K_matrix.size() << "x" << 
                     (K_matrix.empty() ? 0 : K_matrix[0].size()) << std::endl;
    
    // Step 3: SVD of small matrix K with correct dimensions
    Vector<Vector<Real>> U_small, Vt_small;
    Vector<Real> s_new;
    
    std::cout << "*** CALLING smallSVD FUNCTION ***" << std::endl;
    std::cout.flush();
    amrex::Print() << "*** CALLING smallSVD FUNCTION ***" << std::endl;
    
    smallSVD(K_matrix, U_small, s_new, Vt_small);
    
    std::cout << "*** RETURNED FROM smallSVD FUNCTION ***" << std::endl;
    std::cout.flush();
    amrex::Print() << "*** RETURNED FROM smallSVD FUNCTION ***" << std::endl;
    
    if (s_new.empty()) {
        amrex::Print() << "Warning: SVD of K matrix failed, skipping update" << std::endl;
        return;
    }
    
    // For the Brand algorithm, when we don't add new basis, keep original rank
    // Only increase rank when we actually add a new basis vector
    int effective_rank;
    if (add_new_basis) {
        effective_rank = std::min(static_cast<int>(s_new.size()), max_rank);
    } else {
        // Don't increase rank if we didn't add new basis vector
        effective_rank = std::min(current_rank, max_rank);
        // Also, only keep the largest 'effective_rank' singular values
        if (s_new.size() > effective_rank) {
            s_new.resize(effective_rank);
        }
    }
    
    amrex::Print() << "  Effective rank after SVD: " << effective_rank << std::endl;
    amrex::Print() << "  K matrix SVD singular values range: [" 
                   << s_new[effective_rank-1] << ", " << s_new[0] << "]" << std::endl;
    
    if (effective_rank == 0) {
        amrex::Print() << "Warning: No singular values, skipping update" << std::endl;
        return;
    }
    
    // Step 4: Update U basis with correct Brand algorithm implementation
    //
    // Brand's algorithm:  U_new[:,i] = [U_old | p_hat] * U_small[:,i]
    //   where p_hat = orthog_vec / residual_norm  (unit vector)
    //
    // We then apply reorthogonalization for numerical stability, but MUST
    // record the actual scaling factor and compensate s_new accordingly so
    // that  Φ = U_new · diag(s_new · data_scale_factor) · V_new^T  still holds.
    //
    // Specifically: if after GS we have U_new[i] = raw_vec / u_norm, then
    // the singular value must be scaled up by u_norm:  s_new[i] *= u_norm.

    // Precompute unit orthogonal residual (p_hat) used in Brand update
    MultiFab p_hat(ba, dm, new_column.nComp(), new_column.nGrowVect());
    if (add_new_basis) {
        MultiFab::Copy(p_hat, orthog_vec, 0, 0, new_column.nComp(), new_column.nGrowVect());
        Real orthog_norm = norm(p_hat);
        if (orthog_norm > tolerance)
            p_hat.mult(1.0 / orthog_norm);   // p_hat is the unit residual direction
    }

    Vector<MultiFab> U_new(effective_rank);
    for (int i = 0; i < effective_rank; ++i) {
        U_new[i].define(ba, dm, new_column.nComp(), new_column.nGrowVect());
        U_new[i].setVal(0.0);

        // Brand algorithm: U_new[:,i] = [U_old | p_hat] * U_small[:,i]
        // Contribution from existing U vectors
        for (int j = 0; j < current_rank && j < (int)U_small.size(); ++j) {
            if (i < (int)U_small[j].size() && std::abs(U_small[j][i]) > tolerance * 1e-6) {
                MultiFab::Saxpy(U_new[i], U_small[j][i], U[j], 0, 0,
                               new_column.nComp(), new_column.nGrowVect());
            }
        }

        // Contribution from new unit orthogonal direction p_hat
        if (add_new_basis && current_rank < (int)U_small.size() &&
            i < (int)U_small[current_rank].size() &&
            std::abs(U_small[current_rank][i]) > tolerance * 1e-6) {
            MultiFab::Saxpy(U_new[i], U_small[current_rank][i], p_hat, 0, 0,
                           new_column.nComp(), new_column.nGrowVect());
        }

        // Reorthogonalize against already-built U_new columns (numerical safety).
        // Track the accumulated scaling so we can compensate s_new[i].
        for (int prev = 0; prev < i; ++prev) {
            Real overlap = dotProduct(U_new[i], U_new[prev]);
            if (std::abs(overlap) > tolerance * 1e-3) {
                MultiFab::Saxpy(U_new[i], -overlap, U_new[prev], 0, 0,
                               new_column.nComp(), new_column.nGrowVect());
            }
        }

        // Normalize and record the actual norm so we can correct s_new[i].
        // If ||raw_vec|| = u_norm ≠ 1, then:
        //   U_new[i] = raw_vec / u_norm
        //   s_new[i] must be multiplied by u_norm to keep U Σ V^T intact.
        Real u_norm = norm(U_new[i]);
        if (u_norm > tolerance) {
            U_new[i].mult(1.0 / u_norm);
            s_new[i] *= u_norm;   // ← compensate: keeps Φ = U Σ V^T exact
        } else {
            amrex::Print() << "Warning: U vector " << i << " has very small norm: " << u_norm << std::endl;
        }
    }
    
    // Step 5: Update V matrix using CORRECT Brand's algorithm
    // 在Brand算法中，V矩阵的更新规则是：
    // 新的V矩阵 = [V_old  0] * Vt_small^T
    //            [0^T   1]
    // 其中Vt_small是K矩阵SVD得到的V^T矩阵
    
    amrex::Print() << "  Updating V matrix: from " << V.size() << "x" << (V.empty() ? 0 : V[0].size()) 
                   << " to " << data_count << "x" << effective_rank << std::endl;
    
    Vector<Vector<Real>> V_new(data_count);
    for (int i = 0; i < data_count; ++i) {
        V_new[i].resize(effective_rank, 0.0);
    }
    
    if (effective_rank > 0 && !Vt_small.empty()) {
        // 对于已有的时间步（前data_count-1个）
        for (int t = 0; t < data_count - 1; ++t) {  // 时间步索引
            for (int j = 0; j < effective_rank; ++j) {  // 新模态索引
                Real sum = 0.0;
                
                // V_new[t][j] = sum_k V_old[t][k] * Vt_small[j][k]
                // 注意：Vt_small是行主序的，即Vt_small[i][j] = (V^T)[i][j] = V[j][i]
                int old_modes = std::min(current_rank, static_cast<int>(Vt_small[0].size()));
                for (int k = 0; k < old_modes; ++k) {
                    if (t < V.size() && k < V[t].size() && j < Vt_small.size()) {
                        sum += V[t][k] * Vt_small[j][k];
                    }
                }
                V_new[t][j] = sum;
            }
        }
        
        // 对于新的时间步（最后一个，索引为data_count-1）
        // 新时间步的处理取决于是否添加了新基向量
        int new_time_step = data_count - 1;
        for (int j = 0; j < effective_rank; ++j) {
            if (add_new_basis && j < Vt_small.size() && current_rank < Vt_small[j].size()) {
                // 添加了新基向量：新时间步对应K矩阵的最后一行
                // 即Vt_small[:, current_rank]
                V_new[new_time_step][j] = Vt_small[j][current_rank];
            } else if (!add_new_basis && j < Vt_small.size() && current_rank < Vt_small[j].size()) {
                // 没添加新基向量：新时间步对应K矩阵的最后一列
                // 即Vt_small[:, current_rank] （注意这里K是k x (k+1)矩形矩阵）
                V_new[new_time_step][j] = Vt_small[j][current_rank];
            } else {
                // 边界情况处理
                V_new[new_time_step][j] = (j == 0) ? 1.0 : 0.0;
            }
        }
        
        amrex::Print() << "  V matrix update completed successfully" << std::endl;
    } else {
        amrex::Print() << "Warning: Empty Vt_small matrix, V update may be incorrect" << std::endl;
    }
    
    // Print detailed V matrix for debugging
    std::cout << "\n" << std::string(80, '*') << std::endl;
    std::cout << "**** DETAILED V MATRIX OUTPUT ****" << std::endl;
    std::cout << "V matrix dimensions: " << data_count << " x " << effective_rank << std::endl;
    
    for (int i = 0; i < data_count; ++i) {
        std::cout << "V[" << i << "]: [";
        for (int j = 0; j < effective_rank; ++j) {
            std::cout << std::setprecision(8) << std::scientific << V_new[i][j];
            if (j < effective_rank - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }
    
    // Print some statistics for debugging
    int total_nonzeros = 0;
    for (int i = 0; i < data_count; ++i) {
        int row_nonzeros = 0;
        for (int j = 0; j < effective_rank; ++j) {
            if (std::abs(V_new[i][j]) > tolerance * 1e-6) {
                row_nonzeros++;
                total_nonzeros++;
            }
        }
        if (i < 5) {  // Print first 5 rows for debugging
            std::cout << "    V_new[" << i << "] nonzeros: " << row_nonzeros << std::endl;
        }
    }
    std::cout << "    Total V matrix nonzeros: " << total_nonzeros << std::endl;
    std::cout << std::string(80, '*') << std::endl;
    amrex::Print() << "=== End V Matrix Output ===\n" << std::endl;
    
    // Step 6: Update stored values with validation and truncation
    current_rank = effective_rank;
    
    // Update stored matrices
    U = std::move(U_new);
    V = std::move(V_new);
    singular_values.resize(current_rank);
    for (int i = 0; i < current_rank; ++i) {
        singular_values[i] = s_new[i] * data_scale_factor;  // Restore to original data scale
    }
    
    // Apply singular value truncation for numerical stability
    Real largest_sv = (current_rank > 0) ? singular_values[0] : 0.0;
    Real truncation_threshold = largest_sv * 1e-12;  // Relative threshold
    int truncated_rank = current_rank;
    
    for (int i = 0; i < current_rank; ++i) {
        if (singular_values[i] < truncation_threshold) {
            truncated_rank = i;
            amrex::Print() << "  Truncating rank from " << current_rank << " to " << truncated_rank 
                           << " (threshold=" << truncation_threshold << ")" << std::endl;
            break;
        }
    }
    
    // Apply truncation if needed
    if (truncated_rank < current_rank) {
        current_rank = truncated_rank;
        singular_values.resize(current_rank);
        U.resize(current_rank);
        for (int i = 0; i < data_count; ++i) {
            V[i].resize(current_rank);
        }
    }
    
    // Validate results
    Real total_energy = 0.0;
    for (int i = 0; i < current_rank; ++i) {
        total_energy += singular_values[i] * singular_values[i];
    }
    
    amrex::Print() << "  SVD Update completed:" << std::endl;
    amrex::Print() << "    Current rank: " << current_rank << std::endl;
    amrex::Print() << "    Largest singular value: " << (current_rank > 0 ? singular_values[0] : 0.0) << std::endl;
    amrex::Print() << "    Smallest singular value: " << (current_rank > 0 ? singular_values[current_rank-1] : 0.0) << std::endl;
    amrex::Print() << "    Total energy: " << total_energy << std::endl;
    
    // Output V matrix after SVD update
    printVMatrix();
}

Real IncrementalSVD::orthogonalize(MultiFab& vec, Vector<Real>& coeffs)
{
    coeffs.resize(current_rank);
    
    // Modified Gram-Schmidt process for better numerical stability
    for (int i = 0; i < current_rank; ++i) {
        coeffs[i] = dotProduct(vec, U[i]);
        
        // Subtract projection with numerical stability check
        if (std::abs(coeffs[i]) > tolerance * 0.01) {
            MultiFab::Saxpy(vec, -coeffs[i], U[i], 0, 0, 
                           vec.nComp(), vec.nGrowVect());
        } else {
            coeffs[i] = 0.0;  // Set very small coefficients to zero
        }
    }
    
    // Additional orthogonalization step for better numerical stability
    if (current_rank > 0) {
        Vector<Real> correction_coeffs(current_rank);
        for (int i = 0; i < current_rank; ++i) {
            correction_coeffs[i] = dotProduct(vec, U[i]);
            if (std::abs(correction_coeffs[i]) > tolerance * 0.01) {
                MultiFab::Saxpy(vec, -correction_coeffs[i], U[i], 0, 0, 
                               vec.nComp(), vec.nGrowVect());
                coeffs[i] += correction_coeffs[i];  // Update total coefficient
            }
        }
    }
    
    // Return norm of orthogonal component
    Real residual_norm = norm(vec);
    
    // If residual is small, set it exactly to zero to avoid numerical noise
    if (residual_norm < tolerance) {
        vec.setVal(0.0);
        return 0.0;
    }
    
    return residual_norm;
}

void IncrementalSVD::smallSVD(const Vector<Vector<Real>>& matrix,
                             Vector<Vector<Real>>& U_small,
                             Vector<Real>& s_vec,
                             Vector<Vector<Real>>& Vt_small)
{
    int n = matrix.size();      // rows
    int m = matrix[0].size();   // columns
    
    if (n == 0 || m == 0) {
        amrex::Print() << "Warning: Empty matrix in smallSVD" << std::endl;
        return;
    }
    
    // DEBUG: Print K matrix details
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "=== DETAILED K MATRIX DEBUG ===" << std::endl;
    std::cout << "K matrix dimensions: " << n << " x " << m << std::endl;
    std::cout << "K matrix contents:" << std::endl;
    std::cout.flush();
    for (int i = 0; i < n; ++i) {
        std::cout << "  K[" << i << "] = [";
        for (int j = 0; j < m; ++j) {
            std::cout << std::setprecision(8) << std::scientific << matrix[i][j];
            if (j < m - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }
    
    // Calculate matrix norms for analysis
    double frobenius_norm = 0.0;
    double max_element = 0.0;
    double min_element = 1e100;
    
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            double val = std::abs(matrix[i][j]);
            frobenius_norm += matrix[i][j] * matrix[i][j];
            max_element = std::max(max_element, val);
            if (val > 1e-100) min_element = std::min(min_element, val);
        }
    }
    frobenius_norm = std::sqrt(frobenius_norm);
    
    std::cout << "K matrix Frobenius norm: " << std::scientific << frobenius_norm << std::endl;
    std::cout << "K matrix max element: " << std::scientific << max_element << std::endl;
    std::cout << "K matrix min nonzero element: " << std::scientific << min_element << std::endl;
    std::cout << "K matrix condition number estimate: " << std::scientific << max_element/min_element << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    // Convert to column-major format for LAPACK
    Vector<double> A(n * m);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) {
            A[j * n + i] = matrix[i][j];
        }
    }
    
    // Prepare outputs
    int min_nm = std::min(n, m);
    Vector<double> s(min_nm);
    Vector<double> U_lapack(n * min_nm);
    Vector<double> Vt_lapack(min_nm * m);
    
    // LAPACK workspace query
    char jobu = 'S';   // Compute first min(n,m) columns of U
    char jobvt = 'S';  // Compute first min(n,m) rows of V^T
    int lda = n;
    int ldu = n;
    int ldvt = min_nm;
    int lwork = -1;
    Vector<double> work(1);
    int info;
    
    // Query optimal workspace size
    dgesvd_(&jobu, &jobvt, &n, &m, A.data(), &lda, s.data(),
            U_lapack.data(), &ldu, Vt_lapack.data(), &ldvt,
            work.data(), &lwork, &info);
    
    if (info != 0) {
        amrex::Print() << "LAPACK workspace query failed: " << info << std::endl;
        return;
    }
    
    // Allocate optimal workspace
    lwork = static_cast<int>(work[0]);
    work.resize(lwork);
    
    // Perform SVD
    dgesvd_(&jobu, &jobvt, &n, &m, A.data(), &lda, s.data(),
            U_lapack.data(), &ldu, Vt_lapack.data(), &ldvt,
            work.data(), &lwork, &info);
    
    if (info != 0) {
        amrex::Print() << "LAPACK SVD failed: " << info << std::endl;
        return;
    }
    
    // Convert back to AMReX format
    U_small.resize(n);
    for (int i = 0; i < n; ++i) {
        U_small[i].resize(min_nm);
        for (int j = 0; j < min_nm; ++j) {
            U_small[i][j] = U_lapack[j * n + i];
        }
    }
    
    s_vec.resize(min_nm);
    for (int i = 0; i < min_nm; ++i) {
        s_vec[i] = s[i];
    }
    
    Vt_small.resize(min_nm);
    for (int i = 0; i < min_nm; ++i) {
        Vt_small[i].resize(m);
        for (int j = 0; j < m; ++j) {
            Vt_small[i][j] = Vt_lapack[i * m + j];
        }
    }
    
    amrex::Print() << "LAPACK SVD completed successfully. Rank: " << min_nm 
                   << ", Largest singular value: " << s_vec[0] << std::endl;
}

void IncrementalSVD::reconstruct(MultiFab& result, int mode_index, int k) const
{
    if (k < 0) k = current_rank;
    k = std::min(k, current_rank);
    
    if (mode_index >= data_count) {
        amrex::Abort("Mode index out of range");
    }
    
    result.setVal(0.0);
    
    for (int i = 0; i < k; ++i) {
        Real coeff = singular_values[i] * V[mode_index][i];
        MultiFab::Saxpy(result, coeff, U[i], 0, 0, 
                       result.nComp(), result.nGrowVect());
    }
}

Vector<Real> IncrementalSVD::project(const MultiFab& data) const
{
    Vector<Real> coeffs(current_rank);
    
    for (int i = 0; i < current_rank; ++i) {
        coeffs[i] = dotProduct(data, U[i]);
    }
    
    return coeffs;
}

Real IncrementalSVD::dotProduct(const MultiFab& a, const MultiFab& b) const
{
    Real result = 0.0;
    
    for (MFIter mfi(a); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& a_arr = a.const_array(mfi);
        const auto& b_arr = b.const_array(mfi);
        
        Real local_sum = 0.0;
        amrex::Loop(bx, [&] (int i, int j, int k)
        {
            for (int n = 0; n < a.nComp(); ++n) {
                local_sum += a_arr(i,j,k,n) * b_arr(i,j,k,n);
            }
        });
        result += local_sum;
    }
    
    ParallelDescriptor::ReduceRealSum(result);
    return result;
}

Real IncrementalSVD::norm(const MultiFab& a) const
{
    return std::sqrt(dotProduct(a, a));
}

Real IncrementalSVD::getCompressionRatio() const
{
    if (current_rank == 0 || data_count == 0) return 0.0;
    
    long long original_size = static_cast<long long>(data_size) * data_count;
    long long compressed_size = static_cast<long long>(data_size) * current_rank + 
                               static_cast<long long>(data_count) * current_rank + 
                               current_rank;  // U + V + singular values
    
    return static_cast<Real>(original_size) / compressed_size;
}

void IncrementalSVD::printInfo() const
{
    amrex::Print() << "\n=== Incremental SVD Information ===" << std::endl;
    amrex::Print() << "Data vectors processed: " << data_count << std::endl;
    amrex::Print() << "Current rank: " << current_rank << std::endl;
    amrex::Print() << "Max rank: " << max_rank << std::endl;
    amrex::Print() << "Data size per vector: " << data_size << std::endl;
    amrex::Print() << "Compression ratio: " << getCompressionRatio() << "x" << std::endl;
    
    if (current_rank > 0) {
        amrex::Print() << "Singular values:" << std::endl;
        for (int i = 0; i < current_rank; ++i) {
            amrex::Print() << "  σ[" << i << "] = " << singular_values[i] << std::endl;
        }
        
        Real energy_ratio = 0.0;
        Real total_energy = 0.0;
        for (int i = 0; i < current_rank; ++i) {
            total_energy += singular_values[i] * singular_values[i];
        }
        
        amrex::Print() << "Energy captured by modes:" << std::endl;
        Real cumulative_energy = 0.0;
        for (int i = 0; i < current_rank; ++i) {
            cumulative_energy += singular_values[i] * singular_values[i];
            Real ratio = cumulative_energy / total_energy;
            amrex::Print() << "  First " << (i+1) << " modes: " 
                          << ratio * 100.0 << "%" << std::endl;
        }
    }
    amrex::Print() << "==============================\n" << std::endl;
}

void IncrementalSVD::multiFabToVector(const MultiFab& mf, Vector<Real>& vec) const
{
    vec.clear();
    
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& arr = mf.const_array(mfi);
        
        amrex::Loop(bx, [&] (int i, int j, int k)
        {
            for (int n = 0; n < mf.nComp(); ++n) {
                vec.push_back(arr(i,j,k,n));
            }
        });
    }
}

void IncrementalSVD::vectorToMultiFab(const Vector<Real>& vec, MultiFab& mf) const
{
    int idx = 0;
    
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);
        
        amrex::Loop(bx, [&] (int i, int j, int k)
        {
            for (int n = 0; n < mf.nComp(); ++n) {
                if (idx < vec.size()) {
                    arr(i,j,k,n) = vec[idx++];
                }
            }
        });
    }
}

void IncrementalSVD::printVMatrix() const
{
    amrex::Print() << "\n=== V MATRIX DEBUG OUTPUT ===" << std::endl;
    amrex::Print() << "Current rank: " << current_rank << std::endl;
    amrex::Print() << "Data count: " << data_count << std::endl;
    amrex::Print() << "V matrix dimensions: " << V.size() << " x " << (V.size() > 0 ? V[0].size() : 0) << std::endl;
    
    if (V.size() == 0) {
        amrex::Print() << "V matrix is empty!" << std::endl;
        amrex::Print() << "=============================\n" << std::endl;
        return;
    }
    
    // Print V matrix (up to 10x10 for readability)
    int max_rows = std::min(10, (int)V.size());
    int max_cols = V.size() > 0 ? std::min(10, (int)V[0].size()) : 0;
    
    amrex::Print() << "V matrix (showing up to " << max_rows << "x" << max_cols << "):" << std::endl;
    for (int i = 0; i < max_rows; ++i) {
        amrex::Print() << "V[" << i << "]: ";
        for (int j = 0; j < max_cols; ++j) {
            if (j < V[i].size()) {
                amrex::Print() << std::scientific << std::setprecision(6) << V[i][j] << "  ";
            }
        }
        amrex::Print() << std::endl;
    }
    
    if (V.size() > max_rows || (V.size() > 0 && V[0].size() > max_cols)) {
        amrex::Print() << "... (matrix truncated for display)" << std::endl;
    }
    
    // Also print singular values for context
    amrex::Print() << "\nCorresponding singular values:" << std::endl;
    int max_sv = std::min(10, (int)singular_values.size());
    for (int i = 0; i < max_sv; ++i) {
        amrex::Print() << "σ[" << i << "] = " << std::scientific << std::setprecision(6) 
                       << singular_values[i] << std::endl;
    }
    
    amrex::Print() << "=============================\n" << std::endl;
}