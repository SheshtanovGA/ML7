import numpy as np
from Neuron import Neuron


class Layer:
    def __init__(self, n_neurons, n_input, learning_rate):
        self.neurons = []
        for i in range(n_neurons):
            self.neurons.append(Neuron(n_input, learning_rate))
        self.outputs = []

    def forward(self, inputs):
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron.activate(inputs))
        self.outputs = outputs
        return np.array(outputs)

    def backward_exit(self, real):
        real_array = np.array(real)
        for i, neuron in enumerate(self.neurons):
            target = real_array[i] if i < len(real_array) else real_array[0]
            neuron.error_exit(target)
            neuron.update_w_bias()

    def backward_hidden(self, next_w, next_deltas):
        for i, neuron in enumerate(self.neurons):
            temp_w = [w[i] for w in next_w]
            neuron.error_hidden(temp_w, next_deltas)
            neuron.update_w_bias()
