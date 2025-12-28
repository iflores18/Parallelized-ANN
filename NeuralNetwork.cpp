#include "NeuralNetwork.hpp"
#include <cmath>

NeuralNetwork::NeuralNetwork(std::vector<uint> topology, Scalar learningRate)
{
    this->topology = topology;
    this->learningRate = learningRate;
    
    for (uint i = 0; i < topology.size(); i++) {
        if (i == topology.size() - 1)
            neuronLayers.push_back(new RowVector(topology[i]));
        else
            neuronLayers.push_back(new RowVector(topology[i] + 1));

        cacheLayers.push_back(new RowVector(neuronLayers[i]->size()));
        deltas.push_back(new RowVector(neuronLayers[i]->size()));

        if (i != topology.size() - 1) {
            neuronLayers.back()->coeffRef(topology[i]) = 1.0;
            cacheLayers.back()->coeffRef(topology[i]) = 1.0;
        }

        if (i > 0) {
            if (i != topology.size() - 1) {
                weights.push_back(new Matrix(topology[i - 1] + 1, topology[i] + 1));
                weights.back()->setRandom();
                weights.back()->col(topology[i]).setZero();
                weights.back()->coeffRef(topology[i - 1], topology[i]) = 1.0;
            }
            else {
                weights.push_back(new Matrix(topology[i - 1] + 1, topology[i]));
                weights.back()->setRandom();
            }
        }
    }
}

void NeuralNetwork::propagateForward(RowVector& input)
{
    neuronLayers.front()->block(0, 0, 1, neuronLayers.front()->size() - 1) = input;

    for (uint i = 1; i < topology.size(); i++) {
        (*cacheLayers[i]) = (*neuronLayers[i - 1]) * (*weights[i - 1]);
        
        // FIXED: Only apply activation to hidden layers, NOT output layer
        if (i < topology.size() - 1) {
            // Hidden layer: apply tanh activation
            for (uint j = 0; j < topology[i]; j++) {
                neuronLayers[i]->coeffRef(j) = activationFunction(cacheLayers[i]->coeffRef(j));
            }
        } else {
            // Output layer: linear (no activation)
            for (uint j = 0; j < topology[i]; j++) {
                neuronLayers[i]->coeffRef(j) = cacheLayers[i]->coeffRef(j);
            }
        }
    }
}

void NeuralNetwork::calcErrors(RowVector& output)
{
    // Output layer error (no activation derivative needed - linear output)
    (*deltas.back()) = output - (*neuronLayers.back());

    // Backpropagate errors through hidden layers
    for (uint i = topology.size() - 2; i > 0; i--) {
        (*deltas[i]) = (*deltas[i + 1]) * (weights[i]->transpose());
    }
}

void NeuralNetwork::updateWeights()
{
    for (uint i = 0; i < topology.size() - 1; i++) {
        
        if (i != topology.size() - 2) {
            // HIDDEN LAYERS: Use activation derivative
            for (uint c = 0; c < weights[i]->cols() - 1; c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    // Apply tanh derivative for hidden layer
                    Scalar derivative = activationFunctionDerivative(cacheLayers[i + 1]->coeffRef(c));
                    weights[i]->coeffRef(r, c) += 
                        learningRate * 
                        deltas[i + 1]->coeffRef(c) * 
                        derivative * 
                        neuronLayers[i]->coeffRef(r);
                }
            }
        }
        else {
            // OUTPUT LAYER: NO activation derivative (linear output)
            for (uint c = 0; c < weights[i]->cols(); c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    weights[i]->coeffRef(r, c) += 
                        learningRate * 
                        deltas[i + 1]->coeffRef(c) * 
                        // NO derivative here - output is linear
                        neuronLayers[i]->coeffRef(r);
                }
            }
        }
    }
}

void NeuralNetwork::propagateBackward(RowVector& output)
{
    calcErrors(output);
    updateWeights();
}

double NeuralNetwork::train(std::vector<RowVector*> input_data, std::vector<RowVector*> output_data)
{
    double total_mse = 0.0;
    
    for (uint i = 0; i < input_data.size(); i++) {
        propagateForward(*input_data[i]);
        propagateBackward(*output_data[i]);
        
        // Calculate MSE for this sample
        double sample_mse = 0.0;
        for (uint j = 0; j < deltas.back()->size(); j++) {
            sample_mse += deltas.back()->coeffRef(j) * deltas.back()->coeffRef(j);
        }
        sample_mse = std::sqrt(sample_mse / deltas.back()->size());
        total_mse += sample_mse;
        
        // Print progress every 10%
        if ((i + 1) % (input_data.size() / 10) == 0) {
            double progress = ((i + 1) * 100.0) / input_data.size();
            std::cout << "Progress: " << (int)progress << "%" << std::endl;
        }
    }
    
    return total_mse / input_data.size();
}

Scalar activationFunction(Scalar x)
{
    return tanhf(x);
}

Scalar activationFunctionDerivative(Scalar x)
{
    return 1 - tanhf(x) * tanhf(x);
}

void ReadCSV(std::string filename, std::vector<RowVector*>& data)
{
    data.clear();
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return;
    }
    
    std::string line, word;
    
    while (getline(file, line, '\n')) {
        std::stringstream ss(line);
        std::vector<Scalar> parsed_vec;
        
        while (getline(ss, word, ',')) {
            parsed_vec.push_back(Scalar(std::stof(word)));
        }
        
        uint cols = parsed_vec.size();
        data.push_back(new RowVector(cols));
        for (uint i = 0; i < cols; i++) {
            data.back()->coeffRef(i) = parsed_vec[i];
        }
    }
    
    file.close();
    std::cout << "Loaded " << data.size() << " rows from " << filename << std::endl;
}