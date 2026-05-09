#include "IncrementalSVD.H"
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Loop.H>
#include <cmath>
#include <algorithm>

// LAPACK declarations
extern "C" {
    void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
                 double* a, const int* lda, double* s, double* u, const int* ldu,
                 double* vt, const int* ldvt, double* work, const int* lwork, int* info);
}

IncrementalSVD::IncrementalSVD(int max_rank_, Real tolerance_)
    : max_rank(max_rank_), tolerance(tolerance_), current_rank(0), 
      data_count(0), data_size(0)
{
    amrex::Print() << "Initializing Incremental SVD with max_rank=" 
                   << max_rank << ", tolerance=" << tolerance << std::endl;
}

void IncrementalSVD::initialize(const MultiFab& data)
{
    amrex::Print() << "Initializing Incremental SVD with first data vector" << std::endl;
    
    // Store geometry information
    ba = data.boxArray();
    dm = data.DistributionMap();
    data_size = data.nComp() * data.nGrowVect().sum() * ba.numPts();
    
    // Initialize with first data vector
    data_count = 1;
    current_rank = 1;
    
    // Compute norm of first vector
    Real norm_val = norm(data);
    if (norm_val < tolerance) {
        amrex::Print() << "Warning: First data vector has very small norm: " 
                       << norm_val << std::endl;
        current_rank = 0;
        return;
    }
    
    // Initialize U with normalized first vector
    U.resize(1);
    U[0].define(ba, dm, data.nComp(), data.nGrowVect());
    MultiFab::Copy(U[0], data, 0, 0, data.nComp(), data.nGrowVect());
    U[0].mult(1.0 / norm_val);
    
    // Initialize singular values
    singular_values.resize(1);
    singular_values[0] = norm_val;
    
    // Initialize V
    V.resize(1);
    V[0].resize(1);
    V[0][0] = 1.0;
    
    amrex::Print() << "Initialized with rank=" << current_rank 
                   << ", first singular value=" << singular_values[0] << std::endl;
}

void IncrementalSVD::addData(const MultiFab& new_data)
{
    if (current_rank == 0) {
        initialize(new_data);
        return;
    }
    
    data_count++;
    updateSVD(new_data);
}

void IncrementalSVD::updateSVD(const MultiFab& new_column)
{
    amrex::Print() << "Updating SVD with new data vector (count=" << data_count << ")" << std::endl;
    
    // Step 1: Orthogonalize new column against existing U basis
    MultiFab orthog_vec(ba, dm, new_column.nComp(), new_column.nGrowVect());
    MultiFab::Copy(orthog_vec, new_column, 0, 0, new_column.nComp(), new_column.nGrowVect());
    
    Vector<Real> proj_coeffs(current_rank);
    Real residual_norm = orthogonalize(orthog_vec, proj_coeffs);
    
    // Step 2: Build augmented system
    Vector<Vector<Real>> K_matrix(current_rank + 1);
    for (int i = 0; i < current_rank + 1; ++i) {
        K_matrix[i].resize(current_rank + 1, 0.0);
    }
    
    // Fill diagonal with current singular values
    for (int i = 0; i < current_rank; ++i) {
        K_matrix[i][i] = singular_values[i];
    }
    
    // Fill last column with projection coefficients
    for (int i = 0; i < current_rank; ++i) {
        K_matrix[i][current_rank] = proj_coeffs[i];
    }
    
    // Fill last element with residual norm
    K_matrix[current_rank][current_rank] = residual_norm;
    
    // Step 3: SVD of small (k+1) x (k+1) matrix K
    Vector<Vector<Real>> U_small, Vt_small;
    Vector<Real> s_new;
    smallSVD(K_matrix, U_small, s_new, Vt_small);
    
    // Step 4: Update U basis
    Vector<MultiFab> U_new(std::min(current_rank + 1, max_rank));
    for (int i = 0; i < U_new.size(); ++i) {
        U_new[i].define(ba, dm, new_column.nComp(), new_column.nGrowVect());
        U_new[i].setVal(0.0);
        
        // Linear combination of old U vectors
        for (int j = 0; j < current_rank; ++j) {
            if (std::abs(U_small[j][i]) > tolerance) {
                MultiFab::Saxpy(U_new[i], U_small[j][i], U[j], 0, 0, 
                               new_column.nComp(), new_column.nGrowVect());
            }
        }
        
        // Add contribution from new orthogonal vector
        if (residual_norm > tolerance && std::abs(U_small[current_rank][i]) > tolerance) {
            MultiFab::Saxpy(U_new[i], U_small[current_rank][i], orthog_vec, 0, 0,
                           new_column.nComp(), new_column.nGrowVect());
        }
    }
    
    // Step 5: Update V basis
    Vector<Vector<Real>> V_new(data_count);
    for (int i = 0; i < data_count; ++i) {
        V_new[i].resize(std::min(current_rank + 1, max_rank), 0.0);
    }
    
    // Update existing V vectors
    for (int i = 0; i < data_count - 1; ++i) {
        for (int j = 0; j < std::min(current_rank + 1, max_rank); ++j) {
            for (int k = 0; k < current_rank; ++k) {
                V_new[i][j] += V[i][k] * Vt_small[j][k];
            }
        }
    }
    
    // Add new V vector (last column of Vt_small^T)
    for (int j = 0; j < std::min(current_rank + 1, max_rank); ++j) {
        V_new[data_count - 1][j] = Vt_small[j][current_rank];
    }
    
    // Step 6: Update stored values
    current_rank = std::min(current_rank + 1, max_rank);
    
    // Keep only significant singular values
    int significant_rank = 0;
    for (int i = 0; i < s_new.size() && i < max_rank; ++i) {
        if (s_new[i] > tolerance) {
            significant_rank++;
        } else {
            break;
        }
    }
    current_rank = std::min(current_rank, significant_rank);
    
    // Update stored matrices
    U = std::move(U_new);
    V = std::move(V_new);
    singular_values.resize(current_rank);
    for (int i = 0; i < current_rank; ++i) {
        singular_values[i] = s_new[i];
    }
    
    // Resize U and V to current rank
    U.resize(current_rank);
    for (auto& v : V) {
        v.resize(current_rank);
    }
    
    amrex::Print() << "Updated SVD: rank=" << current_rank 
                   << ", largest singular value=" << (current_rank > 0 ? singular_values[0] : 0.0)
                   << ", smallest singular value=" << (current_rank > 0 ? singular_values[current_rank-1] : 0.0)
                   << std::endl;
}

Real IncrementalSVD::orthogonalize(MultiFab& vec, Vector<Real>& coeffs)
{
    coeffs.resize(current_rank);
    
    // Compute projections onto existing basis
    for (int i = 0; i < current_rank; ++i) {
        coeffs[i] = dotProduct(vec, U[i]);
        // Subtract projection
        MultiFab::Saxpy(vec, -coeffs[i], U[i], 0, 0, 
                       vec.nComp(), vec.nGrowVect());
    }
    
    // Return norm of orthogonal component
    return norm(vec);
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