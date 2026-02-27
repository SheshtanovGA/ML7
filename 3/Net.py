import numpy as np
from Layer import Layer


class Net:
    def __init__(self, layers, learning_rate=0.1):
        self.layers = []
        for i in range(1, len(layers)):
            self.layers.append(Layer(layers[i], layers[i-1], learning_rate))

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def backward(self, real):
        self.layers[-1].backward_exit(real)
        for i in range(len(self.layers)-2, -1, -1):
            next_w = []
            next_deltas = []
            for neuron in self.layers[i+1].neurons:
                next_w.append(neuron.w)
                next_deltas.append(neuron.delta)

            self.layers[i].backward_hidden(next_w, next_deltas)

    def train(self, x, y, epochs, info=True):
        losses = []

        for epoch in range(epochs):
            total_loss = 0

            for input_data, target in zip(x, y):
                prediction = self.forward(input_data)

                target_array = np.array(target, dtype=float)
                loss = np.mean((prediction - target_array) ** 2)
                total_loss += loss

                self.backward(target_array)

            avg_loss = total_loss / len(x)
            losses.append(avg_loss)

            if epoch % 100 == 0 and info:
                print(f"Epoch {epoch}, MSE: {avg_loss:.6f}")

        return losses

    def predict(self, X):
        predictions = []
        for x in X:
            output = self.forward(x)[0]
            predictions.append(1 if output > 0.5 else 0)
        return predictions

    def predict_proba(self, X):
        probabilities = []
        for x in X:
            output = self.forward(x)[0]
            probabilities.append(output)
        return probabilities
