#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>
#include "IncrementalSVD.H"

using namespace amrex;

void test_incremental_svd()
{
    Print() << "Starting Incremental SVD test with LAPACK" << std::endl;
    
    // Create a simple 2D domain
    Box domain(IntVect(0,0,0), IntVect(15,15,0));
    BoxArray ba(domain);
    ba.maxSize(8);
    
    DistributionMapping dm(ba);
    
    // Create test MultiFabs
    Vector<MultiFab> test_data(8);
    for (int i = 0; i < 8; ++i) {
        test_data[i].define(ba, dm, 1, 0);
    }
    
    // Generate synthetic data patterns
    Print() << "Generating synthetic data patterns..." << std::endl;
    
    // Pattern 1: Traveling wave
    for (MFIter mfi(test_data[0]); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        Array4<Real> fab = test_data[0].array(mfi);
        
        Loop(box, [=] (int i, int j, int k) {
            Real x = i * 0.1;
            Real y = j * 0.1;
            fab(i,j,k) = sin(2.0 * M_PI * (x + y));
        });
    }
    
    // Pattern 2: Standing wave
    for (MFIter mfi(test_data[1]); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        Array4<Real> fab = test_data[1].array(mfi);
        
        Loop(box, [=] (int i, int j, int k) {
            Real x = i * 0.1;
            Real y = j * 0.1;
            fab(i,j,k) = sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y);
        });
    }
    
    // Pattern 3-4: Gaussian blobs
    for (int p = 2; p < 4; ++p) {
        Real cx = 0.3 + 0.4 * (p - 2);
        Real cy = 0.5;
        
        for (MFIter mfi(test_data[p]); mfi.isValid(); ++mfi) {
            const Box& box = mfi.validbox();
            Array4<Real> fab = test_data[p].array(mfi);
            
            Loop(box, [=] (int i, int j, int k) {
                Real x = i * 0.1;
                Real y = j * 0.1;
                Real r2 = (x - cx)*(x - cx) + (y - cy)*(y - cy);
                fab(i,j,k) = exp(-10.0 * r2);
            });
        }
    }
    
    // Pattern 5-8: Linear combinations with time evolution
    for (int p = 4; p < 8; ++p) {
        Real t = (p - 4) * 0.25;
        for (MFIter mfi(test_data[p]); mfi.isValid(); ++mfi) {
            const Box& box = mfi.validbox();
            Array4<Real> fab = test_data[p].array(mfi);
            Array4<Real const> fab1 = test_data[0].array(mfi);
            Array4<Real const> fab2 = test_data[1].array(mfi);
            
            Loop(box, [=] (int i, int j, int k) {
                fab(i,j,k) = cos(t) * fab1(i,j,k) + sin(t) * fab2(i,j,k);
            });
        }
    }
    
    // Test Incremental SVD with LAPACK
    Print() << "Testing Incremental SVD with max_rank=5..." << std::endl;
    
    IncrementalSVD svd(5, 1e-8);
    
    // Initialize with first vector
    svd.initialize(test_data[0]);
    Print() << "After initialization - Rank: " << svd.getRank() << std::endl;
    
    // Add subsequent vectors
    for (int i = 1; i < 8; ++i) {
        Print() << "Adding data vector " << i << std::endl;
        svd.addData(test_data[i]);
        Print() << "Rank after adding vector " << i << ": " << svd.getRank() << std::endl;
        
        const auto& sing_vals = svd.getSingularValues();
        Print() << "Singular values: ";
        for (int j = 0; j < sing_vals.size(); ++j) {
            Print() << sing_vals[j] << " ";
        }
        Print() << std::endl;
        
        Print() << "Compression ratio: " << svd.getCompressionRatio() << std::endl;
        Print() << std::endl;
    }
    
    // Test reconstruction
    Print() << "Testing reconstruction..." << std::endl;
    MultiFab reconstructed(ba, dm, 1, 0);
    
    svd.reconstruct(reconstructed, 2);  // Reconstruct 3rd data vector
    
    // Check reconstruction error
    MultiFab error(ba, dm, 1, 0);
    MultiFab::Copy(error, test_data[2], 0, 0, 1, 0);
    MultiFab::Subtract(error, reconstructed, 0, 0, 1, 0);
    
    Real max_error = error.norminf();
    Real relative_error = max_error / test_data[2].norminf();
    
    Print() << "Reconstruction test:" << std::endl;
    Print() << "  Max absolute error: " << max_error << std::endl;
    Print() << "  Relative error: " << relative_error << std::endl;
    
    svd.printInfo();
    
    Print() << "Incremental SVD test completed!" << std::endl;
}

int main(int argc, char* argv[])
{
    Initialize(argc, argv);
    
    {
        Print() << "=== LAPACK-based Incremental SVD Test ===" << std::endl;
        test_incremental_svd();
    }
    
    Finalize();
    return 0;
}