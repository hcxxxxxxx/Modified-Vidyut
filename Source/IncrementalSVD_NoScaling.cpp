#include "IncrementalSVD.H"
#include <AMReX_Print.H>
#include <iostream>
#include <iomanip>
#include <fstream>

using namespace amrex;

namespace {
    // LAPACK SVD function
    extern "C" void dgesvd_(char* jobu, char* jobvt, int* m, int* n, 
                           double* a, int* lda, double* s, double* u, int* ldu,
                           double* vt, int* ldvt, double* work, int* lwork, int* info);
}

IncrementalSVD::IncrementalSVD(int max_rank, Real tolerance)
    : max_rank(max_rank), tolerance(tolerance), current_rank(0),
      data_count(0), data_size(0), data_scale_factor(1.0)  // Keep variable but always 1.0
{
    amrex::Print() << "=== IncrementalSVD (NO SCALING VERSION) initialized ===" << std::endl;
    amrex::Print() << "Max rank: " << max_rank << ", Tolerance: " << tolerance << std::endl;
}

void IncrementalSVD::initialize(const MultiFab& data) {
    amrex::Print() << "\n*** INITIALIZING IncrementalSVD (NO SCALING) ***" << std::endl;
    
    ba = data.boxArray();
    dm = data.DistributionMap();
    
    // Calculate data size
    data_size = 0;
    for (MFIter mfi(data); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        data_size += box.numPts() * data.nComp();
    }
    
    // Initialize storage
    U.resize(max_rank);
    V.resize(max_rank);
    singular_values.resize(max_rank, 0.0);
    
    // Add first data
    addData(data);
}

void IncrementalSVD::addData(const MultiFab& new_data) {
    amrex::Print() << "\n*** CALLING addData() (NO SCALING) ***" << std::endl;
    amrex::Print() << "Data count: " << data_count + 1 << std::endl;
    
    if (current_rank == 0) {
        // First data - no scaling applied
        amrex::Print() << "Processing first data vector - NO SCALING APPLIED" << std::endl;
        
        // Convert to vector and calculate norm without scaling
        Vector<Real> data_vector;
        multiFabToVector(new_data, data_vector);
        
        Real data_l2_norm = 0.0;
        for (auto val : data_vector) {
            data_l2_norm += val * val;
        }
        data_l2_norm = std::sqrt(data_l2_norm);
        
        amrex::Print() << "Original data norm: " << std::scientific << data_l2_norm << std::endl;
        amrex::Print() << "NO SCALING APPLIED" << std::endl;
        
        if (data_l2_norm < tolerance) {
            amrex::Print() << "Data norm below tolerance, skipping" << std::endl;
            return;
        }

        // Store first column of U (normalized) - no scaling
        U[0].define(ba, dm, new_data.nComp(), 0);
        MultiFab::Copy(U[0], new_data, 0, 0, new_data.nComp(), 0);
        U[0].mult(1.0 / data_l2_norm);  // Normalize
        
        // Store singular value - no scale factor applied
        singular_values[0] = data_l2_norm;  // Original scale
        
        // Initialize V matrix
        V[0].resize(1, 1.0);
        
        current_rank = 1;
        data_count = 1;
        
        amrex::Print() << "First data processed successfully" << std::endl;
        amrex::Print() << "Singular value[0]: " << singular_values[0] << std::endl;
        amrex::Print() << "Current rank: " << current_rank << std::endl;
        
        return;
    }

    // For subsequent data, call updateSVD
    updateSVD(new_data);
}

void IncrementalSVD::updateSVD(const MultiFab& new_column) {
    amrex::Print() << "\n*** CALLING updateSVD() (NO SCALING) ***" << std::endl;
    amrex::Print() << "Updating SVD with new data (count=" << data_count + 1 << ")" << std::endl;
    amrex::Print() << "Current rank: " << current_rank << std::endl;
    
    if (current_rank == 0) {
        amrex::Print() << "Error: Cannot update SVD with no existing data" << std::endl;
        return;
    }

    // Calculate current data norm - no scaling
    Real current_data_norm = norm(new_column);
    
    amrex::Print() << "*** NO SCALING DEBUG ***" << std::endl;
    amrex::Print() << "Original data norm: " << std::scientific << current_data_norm << std::endl;
    amrex::Print() << "No scaling applied - using data directly" << std::endl;
    amrex::Print() << "*************************" << std::endl;

    // Use original data directly - no scaling
    MultiFab scaled_new_column(ba, dm, new_column.nComp(), 0);
    MultiFab::Copy(scaled_new_column, new_column, 0, 0, new_column.nComp(), 0);
    
    // Project new data onto existing U space
    Vector<Real> projection(current_rank, 0.0);
    for (int j = 0; j < current_rank; ++j) {
        projection[j] = dotProduct(U[j], scaled_new_column);
    }

    // Compute residual
    MultiFab residual(ba, dm, new_column.nComp(), 0);
    MultiFab::Copy(residual, scaled_new_column, 0, 0, new_column.nComp(), 0);
    
    for (int j = 0; j < current_rank; ++j) {
        MultiFab::Saxpy(residual, -projection[j], U[j], 0, 0, new_column.nComp(), 0);
    }

    // Calculate residual norm
    Real residual_norm = norm(residual);
    
    amrex::Print() << "  Orthogonalization: residual_norm = " << std::scientific << residual_norm << std::endl;
    amrex::Print() << "  Tolerance: " << tolerance << std::endl;
    amrex::Print() << "  Current rank: " << current_rank << std::endl;
    amrex::Print() << "  Max rank: " << max_rank << std::endl;

    bool add_new_basis = (residual_norm > tolerance && current_rank < max_rank);
    amrex::Print() << "  Add new basis: " << (add_new_basis ? "true" : "false") << std::endl;

    int new_rank_size = current_rank + (add_new_basis ? 1 : 0);
    amrex::Print() << "  New rank size will be: " << new_rank_size << std::endl;

    if (add_new_basis) {
        amrex::Print() << "  Adding new basis vector to SVD" << std::endl;
        // Normalize residual and add as new basis vector
        U[current_rank].define(ba, dm, new_column.nComp(), 0);
        MultiFab::Copy(U[current_rank], residual, 0, 0, new_column.nComp(), 0);
        U[current_rank].mult(1.0 / residual_norm);
    }

    // Build K matrix for the SVD update
    Vector<Vector<Real>> K(new_rank_size);
    for (int i = 0; i < new_rank_size; ++i) {
        K[i].resize(new_rank_size, 0.0);
    }
    
    // Fill diagonal with existing singular values
    for (int i = 0; i < current_rank; ++i) {
        K[i][i] = singular_values[i];
    }
    
    // Fill last column with projections
    for (int i = 0; i < current_rank; ++i) {
        K[i][new_rank_size - 1] = projection[i];
    }
    
    // Fill bottom-right corner
    if (add_new_basis) {
        K[new_rank_size - 1][new_rank_size - 1] = residual_norm;
    }

    // Condition number estimation for K matrix
    Real max_diag = 0.0, min_diag = 1e20;
    for (int i = 0; i < new_rank_size; ++i) {
        Real diag_val = std::abs(K[i][i]);
        max_diag = std::max(max_diag, diag_val);
        if (diag_val > tolerance) min_diag = std::min(min_diag, diag_val);
    }
    amrex::Print() << "  K matrix condition estimate: max/min = " << std::scientific << max_diag/min_diag << std::endl;
    amrex::Print() << "  K matrix dimensions: " << new_rank_size << "x" << new_rank_size << std::endl;

    // Perform SVD on K matrix
    Vector<Vector<Real>> U_k, Vt_k;
    Vector<Real> sigma_k;
    amrex::Print() << "*** CALLING smallSVD FUNCTION ***" << std::endl;
    smallSVD(K, U_k, sigma_k, Vt_k);
    amrex::Print() << "*** RETURNED FROM smallSVD FUNCTION ***" << std::endl;

    // Count effective rank
    int effective_rank = 0;
    for (int i = 0; i < new_rank_size; ++i) {
        if (sigma_k[i] > tolerance) {
            effective_rank++;
        }
    }
    
    amrex::Print() << "  Effective rank after SVD: " << effective_rank << std::endl;
    
    // Truncate if necessary
    int final_rank = std::min(effective_rank, max_rank);
    
    if (final_rank < new_rank_size) {
        amrex::Print() << "  Truncating rank from " << new_rank_size << " to " << final_rank 
                      << " (threshold=" << std::scientific << tolerance << ")" << std::endl;
    }

    // Store new singular values - no scaling applied
    for (int i = 0; i < final_rank; ++i) {
        singular_values[i] = sigma_k[i];  // No scale factor
    }

    // Update U matrix
    Vector<MultiFab> new_U(final_rank);
    if (add_new_basis) {
        amrex::Print() << "  K matrix SVD singular values range: [" << std::scientific 
                      << sigma_k[final_rank-1] << ", " << sigma_k[0] << "]" << std::endl;
        amrex::Print() << "  Updating V matrix: from " << data_count << "x" << current_rank 
                      << " to " << (data_count + 1) << "x" << final_rank << std::endl;
        
        // Update U = [U_old | new_basis] * U_k
        for (int j = 0; j < final_rank; ++j) {
            new_U[j].define(ba, dm, new_column.nComp(), 0);
            new_U[j].setVal(0.0);
            
            // Multiply with existing U columns
            for (int k = 0; k < current_rank; ++k) {
                MultiFab::Saxpy(new_U[j], U_k[k][j], U[k], 0, 0, new_column.nComp(), 0);
            }
            // Add contribution from new basis vector
            MultiFab::Saxpy(new_U[j], U_k[current_rank][j], U[current_rank], 0, 0, new_column.nComp(), 0);
        }
    } else {
        // Update U = U_old * U_k (no new basis)
        for (int j = 0; j < final_rank; ++j) {
            new_U[j].define(ba, dm, new_column.nComp(), 0);
            new_U[j].setVal(0.0);
            
            for (int k = 0; k < current_rank; ++k) {
                MultiFab::Saxpy(new_U[j], U_k[k][j], U[k], 0, 0, new_column.nComp(), 0);
            }
        }
    }

    // Copy new U back
    U.resize(final_rank);
    for (int i = 0; i < final_rank; ++i) {
        U[i] = std::move(new_U[i]);
    }

    // Update V matrix
    Vector<Vector<Real>> new_V(final_rank);
    for (int j = 0; j < final_rank; ++j) {
        new_V[j].resize(data_count + 1, 0.0);
    }
    
    // Copy and extend existing V matrix
    for (int i = 0; i < data_count; ++i) {
        for (int j = 0; j < final_rank && j < current_rank; ++j) {
            Real sum = 0.0;
            for (int k = 0; k < current_rank; ++k) {
                if (i < static_cast<int>(V[k].size())) {
                    sum += V[k][i] * Vt_k[k][j];
                }
            }
            new_V[j][i] = sum;
        }
    }
    
    // Add new row for the new time step
    for (int j = 0; j < final_rank; ++j) {
        new_V[j][data_count] = Vt_k[new_rank_size - 1][j];
    }

    // Update V matrix storage
    V.resize(final_rank);
    for (int j = 0; j < final_rank; ++j) {
        V[j] = std::move(new_V[j]);
    }

    amrex::Print() << "  V matrix update completed successfully" << std::endl;

    current_rank = final_rank;
    data_count++;
    
    amrex::Print() << "  SVD Update completed:" << std::endl;
    amrex::Print() << "    Current rank: " << current_rank << std::endl;
    amrex::Print() << "    Largest singular value: " << std::fixed << std::setprecision(3) << singular_values[0] << std::endl;
    amrex::Print() << "    Smallest singular value: " << std::scientific << singular_values[current_rank-1] << std::endl;
    
    // Calculate total energy
    Real total_energy = 0.0;
    for (int i = 0; i < current_rank; ++i) {
        total_energy += singular_values[i] * singular_values[i];
    }
    amrex::Print() << "    Total energy: " << std::scientific << total_energy << std::endl;
}

void IncrementalSVD::smallSVD(const Vector<Vector<Real>>& A,
                              Vector<Vector<Real>>& U, Vector<Real>& sigma,
                              Vector<Vector<Real>>& Vt) {
    
    int m = A.size();
    int n = (m > 0) ? A[0].size() : 0;
    
    // Convert to column-major format for LAPACK
    Vector<Real> A_copy(m * n);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            A_copy[i + j * m] = A[i][j];  // Column-major
        }
    }
    
    int min_mn = std::min(m, n);
    Vector<Real> U_flat(m * min_mn);
    sigma.resize(min_mn);
    Vector<Real> Vt_flat(min_mn * n);
    
    char jobu = 'S';   // Compute thin U
    char jobvt = 'S';  // Compute thin Vt
    int lda = m;
    int ldu = m;
    int ldvt = min_mn;
    int lwork = -1;
    int info = 0;
    
    // Query for optimal work size
    Real work_query;
    dgesvd_(&jobu, &jobvt, &m, &n, A_copy.data(), &lda, sigma.data(),
            U_flat.data(), &ldu, Vt_flat.data(), &ldvt, &work_query, &lwork, &info);
    
    lwork = static_cast<int>(work_query);
    Vector<Real> work(lwork);
    
    // Actual SVD computation
    dgesvd_(&jobu, &jobvt, &m, &n, A_copy.data(), &lda, sigma.data(),
            U_flat.data(), &ldu, Vt_flat.data(), &ldvt, work.data(), &lwork, &info);
    
    if (info != 0) {
        amrex::Print() << "LAPACK SVD failed with info = " << info << std::endl;
        return;
    }
    
    // Convert back to 2D format
    U.resize(m);
    for (int i = 0; i < m; ++i) {
        U[i].resize(min_mn);
        for (int j = 0; j < min_mn; ++j) {
            U[i][j] = U_flat[i + j * m];  // Column-major
        }
    }
    
    Vt.resize(min_mn);
    for (int i = 0; i < min_mn; ++i) {
        Vt[i].resize(n);
        for (int j = 0; j < n; ++j) {
            Vt[i][j] = Vt_flat[i + j * min_mn];  // Column-major
        }
    }
    
    amrex::Print() << "LAPACK SVD completed successfully. Rank: " << min_mn 
                  << ", Largest singular value: " << std::fixed << std::setprecision(3) << sigma[0] << std::endl;
}

// Helper functions
Real IncrementalSVD::dotProduct(const MultiFab& a, const MultiFab& b) const {
    Real result = 0.0;
    for (MFIter mfi(a); mfi.isValid(); ++mfi) {
        const FArrayBox& a_fab = a[mfi];
        const FArrayBox& b_fab = b[mfi];
        const Box& box = mfi.validbox();
        
        for (BoxIterator bi(box); bi.ok(); ++bi) {
            const IntVect& iv = bi();
            for (int comp = 0; comp < a.nComp(); ++comp) {
                result += a_fab(iv, comp) * b_fab(iv, comp);
            }
        }
    }
    return result;
}

Real IncrementalSVD::norm(const MultiFab& a) const {
    return std::sqrt(dotProduct(a, a));
}

void IncrementalSVD::multiFabToVector(const MultiFab& mf, Vector<Real>& vec) const {
    vec.clear();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const FArrayBox& fab = mf[mfi];
        const Box& box = mfi.validbox();
        
        for (BoxIterator bi(box); bi.ok(); ++bi) {
            const IntVect& iv = bi();
            for (int comp = 0; comp < mf.nComp(); ++comp) {
                vec.push_back(fab(iv, comp));
            }
        }
    }
}

void IncrementalSVD::vectorToMultiFab(const Vector<Real>& vec, MultiFab& mf) const {
    int idx = 0;
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        FArrayBox& fab = mf[mfi];
        const Box& box = mfi.validbox();
        
        for (BoxIterator bi(box); bi.ok(); ++bi) {
            const IntVect& iv = bi();
            for (int comp = 0; comp < mf.nComp(); ++comp) {
                if (idx < vec.size()) {
                    fab(iv, comp) = vec[idx++];
                }
            }
        }
    }
}

// Other interface methods (simplified implementations)
void IncrementalSVD::printVMatrix() const {
    amrex::Print() << "V Matrix (NO SCALING):" << std::endl;
    for (int j = 0; j < current_rank; ++j) {
        amrex::Print() << "Column " << j << ": ";
        for (int i = 0; i < std::min(5, static_cast<int>(V[j].size())); ++i) {
            amrex::Print() << std::scientific << V[j][i] << " ";
        }
        if (V[j].size() > 5) amrex::Print() << "...";
        amrex::Print() << std::endl;
    }
}

void IncrementalSVD::reconstruct(MultiFab& result, int mode_index, int k) const {
    // Simplified implementation
    if (k == -1 || k > current_rank) k = current_rank;
    result.setVal(0.0);
    // Implementation would reconstruct using U * S * V^T
}

Vector<Real> IncrementalSVD::project(const MultiFab& data) const {
    Vector<Real> coeffs(current_rank);
    for (int i = 0; i < current_rank; ++i) {
        coeffs[i] = dotProduct(U[i], data);
    }
    return coeffs;
}

Real IncrementalSVD::getCompressionRatio() const {
    if (data_count == 0) return 0.0;
    return Real(current_rank * (data_size + data_count)) / Real(data_size * data_count);
}

void IncrementalSVD::printInfo() const {
    amrex::Print() << "\n=== IncrementalSVD Info (NO SCALING) ===" << std::endl;
    amrex::Print() << "Current rank: " << current_rank << std::endl;
    amrex::Print() << "Data count: " << data_count << std::endl;
    amrex::Print() << "Data size: " << data_size << std::endl;
    amrex::Print() << "Compression ratio: " << getCompressionRatio() << std::endl;
    if (current_rank > 0) {
        amrex::Print() << "Singular values: ";
        for (int i = 0; i < std::min(5, current_rank); ++i) {
            amrex::Print() << std::scientific << singular_values[i] << " ";
        }
        if (current_rank > 5) amrex::Print() << "...";
        amrex::Print() << std::endl;
    }
}