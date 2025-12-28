#include <iostream>
#include <fstream>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include "NeuralNetwork.hpp"

typedef std::vector<RowVector*> data;

void genData(std::string filename, int num_samples)
{
    std::ofstream file1(filename + "-in.csv");
    std::ofstream file2(filename + "-out.csv");
    
    srand(time(NULL));
    
    std::cout << "Generating " << num_samples << " training samples..." << std::endl;
    
    for (int r = 0; r < num_samples; r++) {
        Scalar x = rand() / Scalar(RAND_MAX);
        Scalar y = rand() / Scalar(RAND_MAX);
        file1 << x << "," << y << std::endl;
        file2 << (2 * x + 10 + y) << std::endl;
    }
    
    file1.close();
    file2.close();
    
    std::cout << "✓ Data generation complete" << std::endl;
}

int main()
{
    std::cout << "======================================" << std::endl;
    std::cout << "Neural Network Training - Sequential" << std::endl;
    std::cout << "======================================" << std::endl;
    
    const int NUM_SAMPLES = 100000;
    const int EPOCHS = 10;
    
    NeuralNetwork n({2, 128, 64, 32, 1}, 0.0001);  // ← Changed from 0.005
    
    data in_dat, out_dat;
    
    genData("test", NUM_SAMPLES);
    
    // === DATA LOADING ===
    std::cout << "\nLoading data..." << std::endl;
    auto load_start = std::chrono::high_resolution_clock::now();
    
    ReadCSV("test-in.csv", in_dat);
    ReadCSV("test-out.csv", out_dat);
    
    auto load_end = std::chrono::high_resolution_clock::now();
    auto load_duration = std::chrono::duration_cast<std::chrono::milliseconds>(load_end - load_start);
    
    std::cout << "Data loading time: " << load_duration.count() << " ms" << std::endl;
    
    // === TRAINING ===
    std::cout << "\nStarting training (" << EPOCHS << " epochs)..." << std::endl;
    std::cout << "======================================" << std::endl;
    
    auto train_start = std::chrono::high_resolution_clock::now();
    
    std::vector<double> epoch_losses;
    
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        std::cout << "\nEpoch " << (epoch + 1) << "/" << EPOCHS << std::endl;
        
        double avg_mse = n.train(in_dat, out_dat);
        epoch_losses.push_back(avg_mse);
        
        std::cout << "Epoch " << (epoch + 1) << " - Average MSE: " << avg_mse << std::endl;
    }
    
    auto train_end = std::chrono::high_resolution_clock::now();
    auto train_duration = std::chrono::duration_cast<std::chrono::milliseconds>(train_end - train_start);
    
    // === SUMMARY ===
    std::cout << "\n======================================" << std::endl;
    std::cout << "TRAINING SUMMARY" << std::endl;
    std::cout << "======================================" << std::endl;
    std::cout << "Network architecture:   2 → 128 → 64 → 32 → 1" << std::endl;
    std::cout << "Number of samples:      " << NUM_SAMPLES << std::endl;
    std::cout << "Number of epochs:       " << EPOCHS << std::endl;
    std::cout << "--------------------------------------" << std::endl;
    std::cout << "Data loading time:      " << load_duration.count() << " ms" << std::endl;
    std::cout << "Training time:          " << train_duration.count() << " ms ("
              << (train_duration.count() / 1000.0) << " s)" << std::endl;
    std::cout << "--------------------------------------" << std::endl;
    std::cout << "Learning Progress:" << std::endl;
    for (int i = 0; i < epoch_losses.size(); i++) {
        std::cout << "  Epoch " << (i + 1) << ": MSE = " << epoch_losses[i];
        if (i > 0) {
            double improvement = ((epoch_losses[i-1] - epoch_losses[i]) / epoch_losses[i-1]) * 100;
            if (improvement > 0) {
                std::cout << " (↓ " << improvement << "% improvement)";
            } else {
                std::cout << " (↑ " << -improvement << "% worse)";
            }
        }
        std::cout << std::endl;
    }
    std::cout << "======================================" << std::endl;
    
    // Clean up
    for (auto ptr : in_dat) delete ptr;
    for (auto ptr : out_dat) delete ptr;
    
    return 0;
}
