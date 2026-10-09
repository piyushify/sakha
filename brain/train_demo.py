import numpy as np
from brain.linear import forward, loss_and_gradients

rng = np.random.default_rng(7)

# Two inputs, three output classes.
weights = rng.normal(0,0.1,size=(2,3))
bias = np.zeros(3)

# A tiny artificial dataset: three groups of points.
data = [
    (np.array([1.0,0.0]),0),
    (np.array([0.9,0.1]),0),
    (np.array([0.0,1.0]),1),
    (np.array([0.1,0.9]),1),
    (np.array([-1.0,-1.0]),2),
    (np.array([-0.9,-1.1]),2),
]

learning_rate = 0.1

for step in range(1000):
    total_loss = 0.0

    for x, target in data:
        loss, dw, db = loss_and_gradients(
            x,weights,bias,target
        )
        weights -= learning_rate * dw
        bias -= learning_rate * db
        total_loss += loss

    if step % 100 == 0:
        print(f"step={step:4d} loss={total_loss/len(data):.4f}")

print("\nPredictions:")
for x, target in data:
    probabilities = forward(x,weights,bias)
    print(
        f"x={x}, expected={target},"
        f"predicted={int(np.argmax(probabilities))}"
    )