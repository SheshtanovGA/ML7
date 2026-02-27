import numpy as np


def sigma(x):
    return 1 / (1 + np.exp(-x))


def d_sigma(x):
    s = sigma(x)
    return s * (1 - s)


class Neuron:
    def __init__(self, n_input, learning_rate):
        self.learning_rate = learning_rate
        self.input = np.zeros(n_input)
        self.z = 0
        self.a = 0
        self.n_input = n_input
        self.w = np.random.uniform(-0.1, 0.1, size=n_input)
        self.bias = np.random.random()
        self.delta = 0

    def activate(self, inputs):
        self.input = np.array(inputs)
        self.z = np.dot(self.input, self.w) + self.bias
        self.a = sigma(self.z)
        return self.a

    def error_exit(self, real):
        self.delta = (self.a - float(real)) * d_sigma(self.z)

    def error_hidden(self, next_w, next_deltas):
        self.delta = np.dot(next_w, next_deltas) * d_sigma(self.z)

    def update_w_bias(self):
        self.w -= self.learning_rate * self.delta * self.input
        self.bias -= self.learning_rate * self.delta
