#include <AMReX.H>
#include <AMReX_Print.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_MFIter.H>
#include <cmath>
#include "IncrementalSVD.H"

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
            
            amrex::Loop(bx, [&] (int i, int j, int k)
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
    
    amrex::Print() << "\n=== SVD Test Completed Successfully ===" << std::endl;
}

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    
    {
        test_incremental_svd();
    }
    
    amrex::Finalize();
    return 0;
}