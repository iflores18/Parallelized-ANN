#ifndef NEURALNETWORK_HPP
#define NEURALNETWORK_HPP

#include <Eigen/Eigen>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>

typedef float Scalar;
typedef Eigen::MatrixXf Matrix;
typedef Eigen::RowVectorXf RowVector;
typedef Eigen::VectorXf ColVector;

class NeuralNetwork {
public:
    NeuralNetwork(std::vector<uint> topology, Scalar learningRate = Scalar(0.005));
    
    void propagateForward(RowVector& input);
    void propagateBackward(RowVector& output);
    void calcErrors(RowVector& output);
    void updateWeights();
    
    // FIXED: Two parameters
    double train(std::vector<RowVector*> input_data, std::vector<RowVector*> output_data);
    
    std::vector<RowVector*> neuronLayers;
    std::vector<RowVector*> cacheLayers;
    std::vector<RowVector*> deltas;
    std::vector<Matrix*> weights;
    
    // FIXED: Added topology as member variable
    std::vector<uint> topology;
    Scalar learningRate;
};

// Function declarations
Scalar activationFunction(Scalar x);
Scalar activationFunctionDerivative(Scalar x);
void ReadCSV(std::string filename, std::vector<RowVector*>& data);

#endif