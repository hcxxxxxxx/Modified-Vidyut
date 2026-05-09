/**
 * @file test_dmd_prediction.cpp
 * @brief Test DMD prediction functionality with synthetic data
 */

#include "DMD.H"
#include <iostream>
#include <fstream>
#include <cmath>

using namespace vidyut;

// Generate synthetic test data with known dynamics
DMDSolver::Matrix generate_test_data(int n_spatial, int n_temporal, double dt) {
    DMDSolver::Matrix data(n_spatial, std::vector<Real>(n_temporal));
    
    std::cout << "Generating synthetic test data..." << std::endl;
    std::cout << "  Spatial points: " << n_spatial << std::endl;
    std::cout << "  Temporal points: " << n_temporal << std::endl;
    std::cout << "  Time step: " << dt << std::endl;
    
    // Create synthetic dynamics: x(t) = A₁*sin(ω₁*t)*exp(γ₁*t) + A₂*cos(ω₂*t)*exp(γ₂*t)
    // Mode 1: Growing oscillation
    double A1 = 1.0, omega1 = 2.0 * M_PI * 10.0, gamma1 = 0.1;  // 10 Hz, growing
    // Mode 2: Decaying oscillation  
    double A2 = 0.5, omega2 = 2.0 * M_PI * 25.0, gamma2 = -0.05; // 25 Hz, decaying
    
    for (int i = 0; i < n_spatial; ++i) {
        double x = static_cast<double>(i) / (n_spatial - 1); // Spatial coordinate [0,1]
        
        // Spatial modes
        double phi1 = std::sin(M_PI * x);        // First spatial mode
        double phi2 = std::cos(2 * M_PI * x);    // Second spatial mode
        
        for (int j = 0; j < n_temporal; ++j) {
            double t = j * dt;
            
            // Temporal evolution
            double mode1 = A1 * std::sin(omega1 * t) * std::exp(gamma1 * t);
            double mode2 = A2 * std::cos(omega2 * t) * std::exp(gamma2 * t);
            
            // Combine spatial and temporal parts
            data[i][j] = phi1 * mode1 + phi2 * mode2;
            
            // Add small amount of noise
            double noise = 0.01 * (static_cast<double>(rand()) / RAND_MAX - 0.5);
            data[i][j] += noise;
        }
    }
    
    std::cout << "Synthetic data generated with known dynamics:" << std::endl;
    std::cout << "  Mode 1: " << A1 << "*sin(" << omega1/(2*M_PI) << " Hz)*exp(" << gamma1 << "*t)" << std::endl;
    std::cout << "  Mode 2: " << A2 << "*cos(" << omega2/(2*M_PI) << " Hz)*exp(" << gamma2 << "*t)" << std::endl;
    
    return data;
}

void export_matrix(const DMDSolver::Matrix& data, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cout << "Error: Cannot open " << filename << std::endl;
        return;
    }
    
    file << "# Matrix data: " << data.size() << " x " << data[0].size() << std::endl;
    
    for (const auto& row : data) {
        for (size_t j = 0; j < row.size(); ++j) {
            if (j > 0) file << " ";
            file << std::scientific << std::setprecision(12) << row[j];
        }
        file << std::endl;
    }
    
    file.close();
    std::cout << "Exported matrix to " << filename << std::endl;
}

int main() {
    std::cout << "\n=== DMD Prediction Test ===" << std::endl;
    
    // Parameters
    const int n_spatial = 64;      // Spatial grid points
    const int n_training = 100;    // Training time steps  
    const int n_prediction = 10;   // Prediction steps
    const double dt = 1e-4;        // Time step
    const int dmd_rank = 10;       // DMD rank
    const double tolerance = 1e-12; // DMD tolerance
    
    // Generate training data
    auto training_data = generate_test_data(n_spatial, n_training, dt);
    
    // Export training data
    export_matrix(training_data, "training_data.txt");
    
    // Create time vector
    std::vector<Real> time_vector(n_training);
    for (int i = 0; i < n_training; ++i) {
        time_vector[i] = i * dt;
    }
    
    // Initialize DMD solver
    DMDSolver dmd(dmd_rank, tolerance);
    dmd.set_data(training_data, time_vector);
    
    std::cout << "\n--- Running DMD Analysis ---" << std::endl;
    
    // Run standard DMD
    bool success = dmd.run_standard_dmd();
    
    if (!success) {
        std::cout << "DMD analysis failed!" << std::endl;
        return 1;
    }
    
    // Print DMD summary
    dmd.print_summary();
    
    // Export DMD results
    dmd.export_results("test_dmd");
    
    std::cout << "\n--- DMD Future Prediction ---" << std::endl;
    
    // Predict future steps
    auto prediction = dmd.predict_future_steps(n_prediction);
    
    if (prediction.empty()) {
        std::cout << "DMD prediction failed!" << std::endl;
        return 1;
    }
    
    // Export prediction
    export_matrix(prediction, "predicted_data.txt");
    
    std::cout << "\n--- Generate True Future Data for Comparison ---" << std::endl;
    
    // Generate true future data for comparison
    auto true_future = generate_test_data(n_spatial, n_training + n_prediction, dt);
    
    // Extract only the future part
    DMDSolver::Matrix true_prediction(n_spatial, std::vector<Real>(n_prediction));
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < n_prediction; ++j) {
            true_prediction[i][j] = true_future[i][n_training + j];
        }
    }
    
    export_matrix(true_prediction, "true_future_data.txt");
    
    std::cout << "\n--- Prediction Error Analysis ---" << std::endl;
    
    // Compute prediction error
    double total_error = 0.0;
    double total_norm = 0.0;
    
    for (int i = 0; i < n_spatial; ++i) {
        for (int j = 0; j < n_prediction; ++j) {
            double error = prediction[i][j] - true_prediction[i][j];
            total_error += error * error;
            total_norm += true_prediction[i][j] * true_prediction[i][j];
        }
    }
    
    double relative_error = (total_norm > 0) ? std::sqrt(total_error / total_norm) : 0.0;
    
    std::cout << "  Total prediction error: " << std::scientific << std::sqrt(total_error) << std::endl;
    std::cout << "  Relative error: " << std::scientific << relative_error << std::endl;
    std::cout << "  Relative error (%): " << std::fixed << relative_error * 100 << "%" << std::endl;
    
    if (relative_error < 0.1) { // Less than 10% error
        std::cout << "  ✓ DMD prediction SUCCESSFUL!" << std::endl;
    } else {
        std::cout << "  ✗ DMD prediction accuracy could be improved" << std::endl;
    }
    
    std::cout << "\n=== Test Completed ===" << std::endl;
    std::cout << "Files generated:" << std::endl;
    std::cout << "  - training_data.txt (training dataset)" << std::endl;
    std::cout << "  - predicted_data.txt (DMD predictions)" << std::endl;
    std::cout << "  - true_future_data.txt (true future evolution)" << std::endl;
    std::cout << "  - test_dmd_*.txt (DMD analysis results)" << std::endl;
    
    return 0;
}