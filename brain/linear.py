# Imports numpy as np for easier use 
import numpy as np

# defines a function softmax which takes parameter logits
def softmax(logits):
    
    # subtracts largest score from every score to improve stability
    shifted = logits - np.max(logits)

    # calculates e^x exponential for every element
    exp_values = np.exp(shifted)

    # normalizes the values by dividing each value by the sum of all values 
    return exp_values / np.sum(exp_values)

# defines a function forward which takes parameters x, weights, bias
def forward(x, weights, bias):

    # matrix multiplication of x and weights and adds the bias
    logits = x @ weights + bias

    # returns the normalized values
    return softmax(logits)

# defines a function loss_and_gradients which takes parameters x, weights, bias, target
def loss_and_gradients(x, weights, bias, target):

    # runs forward function and gets values
    probabilities = forward(x, weights, bias)

    # calculates loss from the values
    loss = -np.log(probabilities[target] + 1e-12)

    # derivative of softmax combined with cross-entropy.
    d_logits = probabilities.copy()

    # 
    d_logits[target] -= 1.0
    
    # calculates
    d_weights = np.outer(x, d_logits)
    
    #
    d_bias = d_logits.copy()

    #
    return loss, d_weights, d_bias