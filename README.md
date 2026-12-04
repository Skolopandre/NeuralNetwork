# NeuralNetwork

A modular neural network framework written from scratch in **C11**.

This project explores the design and implementation of neural networks in C, with a focus on modular architecture, memory management, and CPU performance.

The goal is to provide a framework where networks can be assembled from reusable layers, while the framework handles forward propagation, backpropagation, training, and parameter optimization.
Here is a light version on an online compiler to show what it does : [https://www.onlinegdb.com/edit/NdFy7Yo91]

> **Work in progress:** This is a personal project under active development. Some components are experimental and may not yet be stable.

## Features

### Network architecture

Networks are built sequentially using a `network_builder`.

Layers share a common interface while keeping their implementation-specific data and operations separate. The generic layer interface provides callbacks for:

- Forward propagation
- Backpropagation
- Parameter updates
- Resource destruction

### Implemented components

| Component | Description | Status |
|---|---|---|
| Dense | Fully connected layer | Implemented |
| Flatten | Flattens layer output | Implemented |
| Reservoir | Recurrent reservoir with trainable readout | Implemented. Need further doc for easy use |
| Fully trainable RNN | Recurrent layer trained through backpropagation | Experimental |
| Convolution | Initial convolution layer implementation | Under development |

### Activation functions

The project currently provides:

- `RELU`
- `LRELU` — Leaky ReLU
- `TANH`
- `LINEAR`
- `SOFTPLUS`

Activation functions can be associated with supported layers.

### Optimizers

Two optimization algorithms are currently available:

- `SGD` — Stochastic Gradient Descent
- `ADAMW` — Adam with decoupled weight decay

Optimizers are implemented separately from layer-specific logic.

### Training and data loading

The training module provides:

- Forward and backward propagation
- Dataset-based training
- Batch training
- Training controllers with stopping criteria
- Prediction and evaluation functions
- Sequential training experiments for recurrent networks

The DataLoader supports datasets stored in the MNIST IDX format.

### Performance

The project explores CPU-level optimizations, including:

- Aligned memory allocation
- Cache-conscious data organization
- Compiler optimizations
- AVX2 vectorization when supported by the target CPU and compiler

GPU computing is not implemented.

## Project structure

```text
.
├── data/                       # Datasets and benchmark data
├── include/                    # Header files
└── src/
    ├── core/                   # Network, builder and training logic
    ├── layer/                  # Layer implementations
    ├── optimizer/              # SGD and AdamW
    ├── activationFunction/     # Activation functions
    ├── Dataloader/             # Dataset loading and preparation
    └── tests/                  # Experiments and examples
```

## Building

### Requirements

- Windows
- CMake **3.29 or newer**
- GCC (MinGW-w64) or a compatible GCC-based toolchain
- A C11-compatible compiler

The current build configuration uses GCC/Clang-style compiler options (`-O3` and `-march=native`). MSVC is not supported by the current CMake configuration.

### 1. Clone the repository

```bash
git clone https://github.com/Skolopandre/NeuralNetwork.git
cd NeuralNetwork
```

### 2. Configure the project

Using MinGW Makefiles:

```bash
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
```

Make sure that both CMake and MinGW's `gcc` are available in your system `PATH`.

### 3. Compile

```bash
cmake --build build --parallel
```

The executable is generated at:

```text
build/bin/NeuralNetwork.exe
```

### 4. Run

The program expects its data files relative to the current working directory.

CMake automatically copies the `data` directory into `build/bin`, so run the executable from that directory:

```powershell
Push-Location .\build\bin
.\NeuralNetwork.exe
Pop-Location
```

## Running the examples

When launched, the program displays an interactive menu:

| Option | Example | Description |
|---|---|---|
| 1 | Speed benchmark | Benchmarks a dense neural network |
| 2 | XOR | Trains a small MLP on the XOR problem |
| 3 | MNIST | Trains and evaluates a dense network on MNIST |
| 4 | Reservoir | Experiments with reservoir computing on Mackey–Glass time series |
| 5 | Recurrent RNN | Experiments with a fully trainable recurrent network |

**Note:** The fully trainable RNN is still experimental and may encounter runtime errors. The reservoir implementation is also experimental, although it can be used for the included time-series experiment.

## Example: building a network

The following example illustrates the builder API used by the project:

```c
network_builder_t builder = builder_init(784);

builder_add_dense(builder, 128, LRELU);
builder_add_dense(builder, 10, LRELU);

Network_t network = init_network(builder, ADAMW);

builder_destroy(builder);

/* Use the network for training or prediction. */

free_network(network);
```

This example creates a multilayer perceptron with:

- 784 input values (flattened 28 × 28 images)
- One hidden layer with 128 neurons
- An output layer with 10 neurons
- Leaky ReLU activations
- AdamW optimization

The builder transfers the constructed layers to the network during initialization. The builder can then be destroyed independently.

## Current development goals

The project is actively evolving. Current areas of development include:

- Improving recurrent network training and validation
- Further developing and validating convolutional layers
- Introducing a tensor representation for multidimensional data
- Improving batch training and gradient accumulation
- Exploring additional CPU optimizations
- Investigating a possible GPU backend in the future

---

This project is primarily an exploration of neural network implementation and software architecture in C. The emphasis is on understanding and implementing the underlying mechanisms rather than relying on an existing machine learning library.
