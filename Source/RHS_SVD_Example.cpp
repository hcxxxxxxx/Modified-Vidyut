/**
 * @file RHS_SVD_Example.cpp
 * @brief Example of using Incremental SVD with RHS data
 */

#include "IncrementalSVD.H"
#include "Vidyut.H"

/**
 * @brief Example class showing how to integrate Incremental SVD with RHS storage
 */
class RHS_SVD_Analyzer
{
public:
    RHS_SVD_Analyzer(int max_rank = 20, Real tolerance = 1e-10)
        : svd(max_rank, tolerance), initialized(false) {}

    /**
     * @brief Process RHS data from a time step
     */
    void processRHS(const Vector<MultiFab>& rhs_data, Real time)
    {
        amrex::Print() << "\n=== Processing RHS data at time " << time << " ===" << std::endl;
        
        // For this example, we'll work with the first level only
        if (rhs_data.size() > 0) {
            if (!initialized) {
                svd.initialize(rhs_data[0]);
                initialized = true;
                time_stamps.push_back(time);
            } else {
                svd.addData(rhs_data[0]);
                time_stamps.push_back(time);
            }
            
            // Print analysis every few steps
            if (time_stamps.size() % 5 == 0) {
                analyzeRHS();
            }
        }
    }

    /**
     * @brief Analyze current RHS SVD decomposition
     */
    void analyzeRHS()
    {
        svd.printInfo();
        
        // Compute reconstruction errors for different rank approximations
        amrex::Print() << "Reconstruction Error Analysis:" << std::endl;
        
        for (int k = 1; k <= std::min(5, svd.getRank()); ++k) {
            Real avg_error = 0.0;
            int count = 0;
            
            // Check reconstruction error for recent data
            int start_idx = std::max(0, static_cast<int>(time_stamps.size()) - 3);
            for (int i = start_idx; i < time_stamps.size(); ++i) {
                MultiFab reconstruction(svd.getU()[0].boxArray(), 
                                      svd.getU()[0].DistributionMap(),
                                      svd.getU()[0].nComp(), 
                                      svd.getU()[0].nGrowVect());
                
                svd.reconstruct(reconstruction, i, k);
                
                // This is a simplified error calculation
                // In practice, you'd compare with original data
                Real recon_norm = computeNorm(reconstruction);
                avg_error += recon_norm;
                count++;
            }
            
            if (count > 0) {
                avg_error /= count;
                amrex::Print() << "  Rank " << k << " average reconstruction norm: " 
                              << avg_error << std::endl;
            }
        }
    }

    /**
     * @brief Predict next RHS based on SVD modes
     */
    void predictNextRHS(MultiFab& prediction, Real next_time)
    {
        if (time_stamps.size() < 3) {
            amrex::Print() << "Not enough data for prediction" << std::endl;
            prediction.setVal(0.0);
            return;
        }
        
        amrex::Print() << "Predicting RHS at time " << next_time << std::endl;
        
        // Simple linear extrapolation in SVD coefficient space
        int recent_idx = time_stamps.size() - 1;
        int prev_idx = time_stamps.size() - 2;
        
        Vector<Real> recent_coeffs = getCoeffsForMode(recent_idx);
        Vector<Real> prev_coeffs = getCoeffsForMode(prev_idx);
        
        Real dt1 = time_stamps[recent_idx] - time_stamps[prev_idx];
        Real dt2 = next_time - time_stamps[recent_idx];
        Real extrapolation_factor = dt2 / dt1;
        
        // Extrapolate coefficients
        Vector<Real> pred_coeffs(recent_coeffs.size());
        for (int i = 0; i < recent_coeffs.size(); ++i) {
            pred_coeffs[i] = recent_coeffs[i] + 
                            extrapolation_factor * (recent_coeffs[i] - prev_coeffs[i]);
        }
        
        // Reconstruct using extrapolated coefficients
        prediction.setVal(0.0);
        const auto& U = svd.getU();
        for (int i = 0; i < pred_coeffs.size(); ++i) {
            MultiFab::Saxpy(prediction, pred_coeffs[i], U[i], 0, 0,
                           prediction.nComp(), prediction.nGrowVect());
        }
        
        amrex::Print() << "Prediction completed with " << svd.getRank() << " modes" << std::endl;
    }

    /**
     * @brief Get dominant modes for analysis
     */
    void getDominantModes(Vector<MultiFab>& modes, int num_modes = 3)
    {
        num_modes = std::min(num_modes, svd.getRank());
        const auto& U = svd.getU();
        const auto& singular_vals = svd.getSingularValues();
        
        modes.resize(num_modes);
        for (int i = 0; i < num_modes; ++i) {
            modes[i].define(U[i].boxArray(), U[i].DistributionMap(),
                           U[i].nComp(), U[i].nGrowVect());
            
            // Scale by singular value to show energy content
            MultiFab::Copy(modes[i], U[i], 0, 0, U[i].nComp(), U[i].nGrowVect());
            modes[i].mult(singular_vals[i]);
        }
        
        amrex::Print() << "Extracted " << num_modes << " dominant RHS modes" << std::endl;
    }

    /**
     * @brief Detect anomalous RHS patterns
     */
    bool detectAnomaly(const MultiFab& current_rhs, Real threshold = 3.0)
    {
        if (!initialized) return false;
        
        // Project current data onto SVD basis
        Vector<Real> coeffs = svd.project(current_rhs);
        
        // Reconstruct using all modes
        MultiFab reconstruction(current_rhs.boxArray(), current_rhs.DistributionMap(),
                               current_rhs.nComp(), current_rhs.nGrowVect());
        
        reconstruction.setVal(0.0);
        const auto& U = svd.getU();
        for (int i = 0; i < coeffs.size(); ++i) {
            MultiFab::Saxpy(reconstruction, coeffs[i], U[i], 0, 0,
                           reconstruction.nComp(), reconstruction.nGrowVect());
        }
        
        // Compute residual
        MultiFab residual(current_rhs.boxArray(), current_rhs.DistributionMap(),
                         current_rhs.nComp(), current_rhs.nGrowVect());
        MultiFab::Copy(residual, current_rhs, 0, 0, current_rhs.nComp(), current_rhs.nGrowVect());
        MultiFab::Subtract(residual, reconstruction, 0, 0, current_rhs.nComp(), current_rhs.nGrowVect());
        
        Real residual_norm = computeNorm(residual);
        Real original_norm = computeNorm(current_rhs);
        
        Real relative_error = (original_norm > 0) ? residual_norm / original_norm : residual_norm;
        
        bool is_anomaly = relative_error > threshold * tolerance;
        
        if (is_anomaly) {
            amrex::Print() << "ANOMALY DETECTED: Relative reconstruction error = " 
                          << relative_error << " (threshold = " << threshold * tolerance << ")" << std::endl;
        }
        
        return is_anomaly;
    }

private:
    IncrementalSVD svd;
    Vector<Real> time_stamps;
    bool initialized;
    Real tolerance = 1e-10;

    Real computeNorm(const MultiFab& mf)
    {
        Real norm_sq = 0.0;
        
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const auto& arr = mf.const_array(mfi);
            
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                for (int n = 0; n < mf.nComp(); ++n) {
                    norm_sq += arr(i,j,k,n) * arr(i,j,k,n);
                }
            });
        }
        
        ParallelDescriptor::ReduceRealSum(norm_sq);
        return std::sqrt(norm_sq);
    }

    Vector<Real> getCoeffsForMode(int mode_idx)
    {
        const auto& V = svd.getV();
        const auto& singular_vals = svd.getSingularValues();
        
        Vector<Real> coeffs(svd.getRank());
        if (mode_idx < V.size()) {
            for (int i = 0; i < svd.getRank(); ++i) {
                coeffs[i] = singular_vals[i] * V[mode_idx][i];
            }
        }
        return coeffs;
    }
};

// Example usage in Vidyut class:
/*
void Vidyut::exampleUseSVDAnalysis()
{
    static RHS_SVD_Analyzer rhs_analyzer(20, 1e-12);
    
    // Process current RHS data
    rhs_analyzer.processRHS(get_rhs_at_time_level(0), get_current_time());
    
    // Detect anomalies
    bool anomaly = rhs_analyzer.detectAnomaly(get_current_rhs(), 2.0);
    if (anomaly) {
        amrex::Print() << "Unusual RHS pattern detected at time " << get_current_time() << std::endl;
    }
    
    // Get prediction for next time step
    MultiFab prediction(rhs_history[0][0].boxArray(), 
                       rhs_history[0][0].DistributionMap(),
                       rhs_history[0][0].nComp(), 
                       rhs_history[0][0].nGrowVect());
    
    Real next_time = get_current_time() + get_dt();
    rhs_analyzer.predictNextRHS(prediction, next_time);
    
    // Extract dominant modes for analysis
    Vector<MultiFab> dominant_modes;
    rhs_analyzer.getDominantModes(dominant_modes, 5);
}
*/