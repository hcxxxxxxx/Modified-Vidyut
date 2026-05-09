#ifndef INCREMENTAL_SVD_H_
#define INCREMENTAL_SVD_H_

#include <AMReX_Vector.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

using namespace amrex;

/**
 * @brief Incremental SVD class for online SVD updates
 * 
 * This class implements incremental SVD decomposition that can efficiently
 * update the SVD when new data vectors are added, without recomputing 
 * the entire SVD from scratch.
 * 
 * The algorithm maintains A = U * S * V^T where:
 * - U: left singular vectors (m x k)
 * - S: singular values (k x k diagonal)
 * - V: right singular vectors (n x k) 
 * - k: current rank (≤ max_rank)
 */
class IncrementalSVD
{
public:
    /**
     * @brief Constructor
     * @param max_rank Maximum rank to maintain
     * @param tolerance Tolerance for rank truncation
     */
    IncrementalSVD(int max_rank = 50, Real tolerance = 1e-12);
    
    /**
     * @brief Destructor
     */
    ~IncrementalSVD() = default;

    /**
     * @brief Initialize with first data vector
     * @param data First data vector (MultiFab)
     */
    void initialize(const MultiFab& data);

    /**
     * @brief Add new data vector and update SVD
     * @param new_data New data vector to add
     */
    void addData(const MultiFab& new_data);

    /**
     * @brief Get current rank
     */
    int getRank() const { return current_rank; }

    /**
     * @brief Get singular values
     */
    const Vector<Real>& getSingularValues() const { return singular_values; }

    /**
     * @brief Get left singular vectors U
     */
    const Vector<MultiFab>& getU() const { return U; }

    /**
     * @brief Get right singular vectors V  
     */
    const Vector<Vector<Real>>& getV() const { return V; }

    /**
     * @brief Get the data scale factor used for numerical stability.
     * U vectors are stored in scaled space (data / data_scale_factor),
     * so inner products with physical-space vectors must account for this.
     */
    Real getDataScaleFactor() const { return data_scale_factor; }

    /**
     * @brief Get raw data size (number of scalar entries per vector)
     */
    int getDataSize() const { return data_size; }

    /**
     * @brief Get how many data vectors have been processed so far
     */
    int getDataCount() const { return data_count; }

    /**
     * @brief Print V matrix for debugging
     */
    void printVMatrix() const;

    /**
     * @brief Reconstruct approximation using first k modes
     * @param k Number of modes to use (default: all)
     * @param result Output MultiFab for reconstruction
     * @param mode_index Which column to reconstruct
     */
    void reconstruct(MultiFab& result, int mode_index, int k = -1) const;

    /**
     * @brief Project new data onto current SVD basis
     * @param data Data to project
     * @return Projection coefficients
     */
    Vector<Real> project(const MultiFab& data) const;

    /**
     * @brief Get compression ratio
     */
    Real getCompressionRatio() const;

    /**
     * @brief Print SVD information
     */
    void printInfo() const;

private:
    int max_rank;           ///< Maximum allowed rank
    Real tolerance;         ///< Truncation tolerance
    int current_rank;       ///< Current rank
    int data_count;         ///< Number of data vectors processed
    int data_size;          ///< Size of each data vector
    Real data_scale_factor; ///< Scale factor for numerical stability
    
    Vector<Real> singular_values;           ///< Singular values (k)
    Vector<MultiFab> U;                     ///< Left singular vectors (m x k)
    Vector<Vector<Real>> V;                 ///< Right singular vectors (n x k)
    
    BoxArray ba;            ///< BoxArray for MultiFab operations
    DistributionMapping dm; ///< Distribution mapping

    /**
     * @brief Update SVD with new column
     * @param new_column New data vector
     */
    void updateSVD(const MultiFab& new_column);

    /**
     * @brief Orthogonalize vector against existing basis
     * @param vec Vector to orthogonalize
     * @param coeffs Coefficients of projection
     * @return Norm of orthogonal component
     */
    Real orthogonalize(MultiFab& vec, Vector<Real>& coeffs);

    /**
     * @brief Perform SVD on small matrix
     * @param matrix Input matrix
     * @param U_small Output U matrix
     * @param s_vec Output singular values
     * @param Vt_small Output V^T matrix
     */
    void smallSVD(const Vector<Vector<Real>>& matrix,
                  Vector<Vector<Real>>& U_small,
                  Vector<Real>& s_vec,
                  Vector<Vector<Real>>& Vt_small);

    /**
     * @brief Truncate SVD to max_rank
     */
    void truncate();

    /**
     * @brief Compute dot product between MultiFabs
     */
    Real dotProduct(const MultiFab& a, const MultiFab& b) const;

    /**
     * @brief Compute norm of MultiFab
     */
    Real norm(const MultiFab& a) const;

    /**
     * @brief Copy MultiFab data to Vector<Real>
     */
    void multiFabToVector(const MultiFab& mf, Vector<Real>& vec) const;

    /**
     * @brief Copy Vector<Real> data to MultiFab
     */
    void vectorToMultiFab(const Vector<Real>& vec, MultiFab& mf) const;
};

#endif