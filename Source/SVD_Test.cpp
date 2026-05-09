#include "IncrementalSVD.H"
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <cmath>

using namespace amrex;

void test_incremental_svd()
{
    amrex::Print() << "\n========================================" << std::endl;
    amrex::Print() << "Testing Incremental SVD Implementation" << std::endl;
    amrex::Print() << "========================================\n" << std::endl;
    
    // Create test geometry
    Box domain(IntVect(0), IntVect(15, 15, 0));  // 16x16x1 grid
    BoxArray ba(domain);
    ba.maxSize(8);  // Maximum 8x8 boxes
    DistributionMapping dm(ba);
    
    amrex::Print() << "Created test domain: " << domain << std::endl;
    amrex::Print() << "Number of boxes: " << ba.size() << std::endl;
    
    // Initialize SVD
    IncrementalSVD svd(10, 1e-10);  // Max rank 10, tolerance 1e-10
    
    // Create test data vectors with known patterns
    Vector<MultiFab> test_data(8);
    
    for (int t = 0; t < 8; ++t) {
        test_data[t].define(ba, dm, 1, 0);  // 1 component, 0 ghost cells
        
        // Create synthetic data: combination of sine waves
        for (MFIter mfi(test_data[t]); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const auto& arr = test_data[t].array(mfi);
            Real time = t * 0.1;
            
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real x = i / 16.0;  
                Real y = j / 16.0;
                
                // Pattern 1: Traveling wave
                Real pattern1 = std::sin(2.0 * M_PI * (x + time));
                
                // Pattern 2: Standing wave  
                Real pattern2 = 0.5 * std::cos(2.0 * M_PI * x) * std::sin(2.0 * M_PI * y);
                
                // Pattern 3: Gaussian blob
                Real dx = x - 0.5;
                Real dy = y - 0.5;  
                Real pattern3 = 0.3 * std::exp(-10.0 * (dx*dx + dy*dy)) * std::cos(5.0 * time);
                
                // Combine patterns
                arr(i,j,k) = pattern1 + pattern2 + pattern3;
            });
        }
        
        amrex::Print() << "Generated test data vector " << t << std::endl;
        
        // Add to SVD
        if (t == 0) {
            svd.initialize(test_data[t]);
        } else {
            svd.addData(test_data[t]);
        }
        
        // Print intermediate results
        if ((t + 1) % 3 == 0) {
            amrex::Print() << "\nAfter processing " << (t+1) << " vectors:" << std::endl;
            svd.printInfo();
        }
    }
    
    // Final analysis
    amrex::Print() << "\n=== Final SVD Analysis ===" << std::endl;
    svd.printInfo();
    
    // Test reconstruction
    amrex::Print() << "\n=== Testing Reconstruction ===" << std::endl;
    
    MultiFab reconstruction(ba, dm, 1, 0);
    MultiFab error(ba, dm, 1, 0);
    
    for (int test_idx = 0; test_idx < 3; ++test_idx) {
        for (int rank = 1; rank <= std::min(5, svd.getRank()); ++rank) {
            svd.reconstruct(reconstruction, test_idx, rank);
            
            // Compute error
            MultiFab::Copy(error, test_data[test_idx], 0, 0, 1, 0);
            MultiFab::Subtract(error, reconstruction, 0, 0, 1, 0);
            
            Real error_norm = 0.0;
            Real orig_norm = 0.0;
            
            for (MFIter mfi(error); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.validbox();
                const auto& err_arr = error.const_array(mfi);
                const auto& orig_arr = test_data[test_idx].const_array(mfi);
                
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    error_norm += err_arr(i,j,k) * err_arr(i,j,k);
                    orig_norm += orig_arr(i,j,k) * orig_arr(i,j,k);
                });
            }
            
            ParallelDescriptor::ReduceRealSum(error_norm);
            ParallelDescriptor::ReduceRealSum(orig_norm);
            
            Real relative_error = std::sqrt(error_norm / orig_norm);
            
            amrex::Print() << "Vector " << test_idx << ", Rank " << rank 
                          << " reconstruction: relative error = " << relative_error << std::endl;
        }
    }
    
    // Test projection
    amrex::Print() << "\n=== Testing Projection ===" << std::endl;
    
    Vector<Real> proj_coeffs = svd.project(test_data[2]);
    amrex::Print() << "Projection coefficients for vector 2:" << std::endl;
    for (int i = 0; i < proj_coeffs.size(); ++i) {
        amrex::Print() << "  coeff[" << i << "] = " << proj_coeffs[i] << std::endl;
    }
    
    amrex::Print() << "\n=== SVD Test Completed Successfully ===" << std::endl;
}

// Example of how to integrate with existing Vidyut class
void integrate_svd_with_vidyut()
{
    amrex::Print() << "\n=== Integration Example ===" << std::endl;
    amrex::Print() << "To integrate with Vidyut class, add to Vidyut.H:" << std::endl;
    amrex::Print() << "  #include \"IncrementalSVD.H\"" << std::endl;
    amrex::Print() << "  std::unique_ptr<IncrementalSVD> rhs_svd;" << std::endl;
    
    amrex::Print() << "\nIn constructor, initialize:" << std::endl;
    amrex::Print() << "  rhs_svd = std::make_unique<IncrementalSVD>(max_rank, tolerance);" << std::endl;
    
    amrex::Print() << "\nIn store_rhs_at_time function, add:" << std::endl;
    amrex::Print() << "  rhs_svd->addData(rhs[0]);  // Process first level" << std::endl;
    
    amrex::Print() << "\nFor analysis, call:" << std::endl;
    amrex::Print() << "  rhs_svd->printInfo();" << std::endl;
    amrex::Print() << "  Vector<MultiFab> modes; rhs_svd->getDominantModes(modes, 3);" << std::endl;
}