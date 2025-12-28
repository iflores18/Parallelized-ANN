CXX = g++
CXXFLAGS = -std=c++11 -O2 -Wall
INCLUDES = -I/usr/include/eigen3
TARGET = neural_net
SOURCES = main.cpp NeuralNetwork.cpp

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -o $(TARGET) $(SOURCES)

clean:
	rm -f $(TARGET) test-in.csv test-out.csv

run: $(TARGET)
	./$(TARGET)

.PHONY: all clean run