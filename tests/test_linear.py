import unittest
import numpy as np

from brain.linear import forward, loss_and_gradients

class LinearNetworkTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([0.4, -0.7])
        self.weights = np.array([
            [0.2, -0.1, 0.3],
            [0.5, 0.4, -0.2],
        ])
        self.bias = np.array([0.1, -0.2, 0.05])
        self.target = 2
    
    def test_probabilities_sum_to_one(self):
        p = forward(self.x, self.weights, self.bias)
        self.assertTrue(np.all(p>=0))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=7)

    def test_gradients_match_finite_differences(self):
        loss, dw, db = loss_and_gradients(
            self.x, self.weights, self.bias, self.target
        )
        eps = 1e-5

        for i in range(self.weights.shape[0]):
            for j in range(self.weights.shape[1]):
                original = self.weights[i, j]

                self.weights[i, j] = original + eps
                plus = loss_and_gradients(
                    self.x, self.weights, self.bias, self.target
                )[0]

                self.weights[i, j] = original - eps
                minus = loss_and_gradients(
                    self.x, self.weights, self.bias, self.target
                )[0]

                self.weights[i, j] = original
                numerical = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(
                    float(dw[i, j]), float(numerical), places=5
                )

            for j in range(len(self.bias)):
                original = self.bias[j]

                self.bias[j] = original + eps
                plus = loss_and_gradients(
                    self.x, self.weights, self.bias, self.target
                )[0]

                self.bias[j] = original - eps
                minus = loss_and_gradients(
                    self.x, self.weights, self.bias, self.target
                )[0]

                self.bias[j] = original
                numerical = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(
                    float(db[j]), float(numerical), places=5
                )

if __name__=="__main__":
    unittest.main()