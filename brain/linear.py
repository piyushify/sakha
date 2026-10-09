import numpy as np

def softmax(logits):
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)

def forward(x, weights, bias):
    logits = x @ weights + bias
    return softmax(logits)

def loss_and_gradients(x, weights, bias, target):
    probabilities = forward(x, weights, bias)
    loss = -np.log(probabilities[target] + 1e-12)

    #Derivative of softmax combined with cross-entropy.
    d_logits = probabilities.copy()
    d_logits[target] -= 1.0
    
    d_weights = np.outer(x, d_logits)
    d_bias = d_logits.copy()

    return loss, d_weights, d_bias