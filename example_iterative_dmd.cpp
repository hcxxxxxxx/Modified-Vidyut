/**
 * @file example_iterative_dmd.cpp  
 * @brief Example showing how to use iterative DMD prediction
 * 
 * This example demonstrates:
 * 1. Training DMD on first 100 steps
 * 2. Using DMD to predict step 101 from step 100
 * 3. Using predicted step 101 to predict step 102
 * 4. Continuing iteratively for 10 prediction steps
 */

#include "DMD.H"
#include <iostream>
#include <fstream>
#include <cmath>

using namespace vidyut;

int main() {
    std::cout << "\n=== Iterative DMD Prediction Example ===" << std::endl;
    
    // Parameters
    const int n_spatial = 64;
    const int n_training = 100;  // Training steps
    const int n_predict = 10;    // Iterative prediction steps
    const double dt = 1e-4;
    
    // Generate synthetic training data
    std::cout << "\n1. Generating training data..." << std::endl;
    
    DMDSolver::Matrix training_data(n_spatial, std::vector<Real>(n_training));
    
    // Synthetic dynamics: growing oscillation
    for (int i = 0; i < n_spatial; ++i) {
        double x = static_cast<double>(i) / (n_spatial - 1);
        for (int j = 0; j < n_training; ++j) {
            double t = j * dt;
            training_data[i][j] = std::sin(M_PI * x) * std::sin(20 * t) * std::exp(0.1 * t);
        }
    }
    
    std::vector<Real> time_vector(n_training);
    for (int i = 0; i < n_training; ++i) {
        time_vector[i] = i * dt;
    }
    
    std::cout << "Training data generated: " << n_spatial << " x " << n_training << std::endl;
    
    // Initialize and train DMD
    std::cout << "\n2. Training DMD model..." << std::endl;
    
    DMDSolver dmd(10, 1e-12);  // rank=10
    dmd.set_data(training_data, time_vector);
    
    bool success = dmd.run_standard_dmd();
    if (!success) {
        std::cout << "DMD training failed!" << std::endl;
        return 1;
    }
    
    dmd.print_summary();
    
    // Get last training solution as starting point
    std::cout << "\n3. Starting iterative prediction..." << std::endl;
    
    std::vector<Real> current_solution(n_spatial);
    for (int i = 0; i < n_spatial; ++i) {
        current_solution[i] = training_data[i][n_training - 1];
    }
    
    Real current_time = time_vector.back();
    dmd.set_current_solution(current_solution, current_time);
    
    // Storage for predictions
    std::vector<std::vector<Real>> all_predictions;
    std::vector<Real> prediction_times;
    
    std::cout << "Starting iterative prediction from time " << current_time << std::endl;
    
    // Iterative prediction loop
    for (int step = 0; step < n_predict; ++step) {
        std::cout << "\n--- Prediction Step " << step + 1 << " ---" << std::endl;
        
        // Predict next step based on current solution
        auto next_solution = dmd.update_and_predict(current_solution, current_time);
        
        if (next_solution.empty()) {
            std::cout << "Prediction failed at step " << step + 1 << std::endl;
            break;
        }
        
        // Update for next iteration (this is the key: use prediction as input)
        current_time += dt;
        current_solution = next_solution;  // Use predicted solution as next input
        
        // Store results
        all_predictions.push_back(next_solution);
        prediction_times.push_back(current_time);
        
        // Compute magnitude
        double magnitude = 0.0;
        for (double val : next_solution) {
            magnitude += val * val;
        }
        
        std::cout << "Predicted t=" << current_time 
                  << ", ||x||=" << std::sqrt(magnitude) << std::endl;
    }
    
    // Export results
    std::cout << "\n4. Exporting results..." << std::endl;
    
    // Export iterative predictions
    {
        std::ofstream file("iterative_predictions.txt");
        file << "# Iterative DMD Predictions\n";
        file << "# " << n_spatial << " spatial points x " << all_predictions.size() << " prediction steps\n";
        file << "# Each column is a prediction step, each row is a spatial point\n";
        
        for (int i = 0; i < n_spatial; ++i) {
            for (size_t j = 0; j < all_predictions.size(); ++j) {
                if (j > 0) file << " ";
                file << std::scientific << all_predictions[j][i];
            }
            file << "\n";
        }
        file.close();
    }
    
    // Export prediction times
    {
        std::ofstream file("prediction_times.txt");
        file << "# Prediction time points\n";
        for (double t : prediction_times) {
            file << std::scientific << t << "\n";
        }
        file.close();
    }
    
    // Generate "true" continuation for comparison
    std::cout << "\n5. Generating true solution for comparison..." << std::endl;
    
    std::vector<std::vector<Real>> true_continuation(n_predict, std::vector<Real>(n_spatial));
    for (int step = 0; step < n_predict; ++step) {
        for (int i = 0; i < n_spatial; ++i) {
            double x = static_cast<double>(i) / (n_spatial - 1);
            double t = (n_training + step) * dt;
            true_continuation[step][i] = std::sin(M_PI * x) * std::sin(20 * t) * std::exp(0.1 * t);
        }
    }
    
    // Compute prediction error
    double total_error = 0.0, total_norm = 0.0;
    for (int step = 0; step < n_predict; ++step) {
        for (int i = 0; i < n_spatial; ++i) {
            double error = all_predictions[step][i] - true_continuation[step][i];
            total_error += error * error;
            total_norm += true_continuation[step][i] * true_continuation[step][i];
        }
    }
    
    double relative_error = std::sqrt(total_error / total_norm);
    
    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Iterative prediction completed for " << n_predict << " steps" << std::endl;
    std::cout << "Relative prediction error: " << relative_error * 100 << "%" << std::endl;
    
    if (relative_error < 0.2) {
        std::cout << "✓ Iterative DMD prediction SUCCESSFUL!" << std::endl;
    } else {
        std::cout << "✗ Prediction error is high, consider:" << std::endl;
        std::cout << "  - Increasing DMD rank" << std::endl;
        std::cout << "  - Using more training data" << std::endl;
        std::cout << "  - Checking system stability" << std::endl;
    }
    
    std::cout << "\nFiles generated:" << std::endl;
    std::cout << "  - iterative_predictions.txt" << std::endl;
    std::cout << "  - prediction_times.txt" << std::endl;
    
    return 0;
}