import numpy as np

def softmax(x):
    x = x - np.max(x)
    p = np.exp(x)
    return p / np.sum(p)

class CharRNN:
    def __init__(self, text, hidden_size=32, seed=7):
        self.chars =sorted(set(text))
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.data = [self.char_to_id[c] for c in text]

        self.vocab_size = len(self.chars)
        self.hidden_size = hidden_size
        rng =np.random.default_rng(seed)

        # All learned parameters start from random initialization.
        self.Wxh = rng.normal(
            0,0.01, (hidden_size, self.vocab_size)
        )
        self.Whh = rng.normal(
            0,0.01, (hidden_size, hidden_size)
        )
        self.Why = rng.normal(
            0,0.01, (self.vocab_size, hidden_size)
        )
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((self.vocab_size, 1))
        self.parameters = [self.Wxh, self.Whh, self.Why, self.bh, self.by]
        self.cache = [np.zeros_like(p) for p in self.parameters]
        self.position = 0
        self.hprev = np.zeros((hidden_size, 1))

    def train_chunk(self, length=40, learning_rate=0.1):
        if self.position + length + 1 >=len(self.data):
            self.position = 0
            self.hprev.fill(0)
        
        start = self.position
        inputs = self.data[start:start + length]
        targets = self.data[start + 1:start + length + 1]

        xs, hs, ps ={}, {-1: self.hprev.copy()}, {}
        loss = 0.0

        for t, (ix, target) in enumerate(zip(inputs,targets)):
            xs[t] = np.zeros((self.vocab_size, 1))
            xs[t][ix] = 1.0

            hs[t] = np.tanh(
                self.Wxh @ xs[t] + self.Whh @ hs[t - 1] + self.bh
            )
            logits = self.Why @ hs[t] + self.by
            ps[t] = softmax(logits.ravel()).reshape(-1,1)
            loss -= np.log(ps[t][target, 0] + 1e-12)

        grads = [np.zeros_like(p) for p in self.parameters]
        dWxh, dWhh, dWhy, dbh, dby = grads
        dhnext = np.zeros_like(self.hprev)

        for t in reversed(range(len(inputs))):
            dy = ps[t].copy()
            dy[targets[t]] -=1.0

            dWhy += dy @ hs[t].T
            dby += dy

            dh = self.Why.T @ dy + dhnext
            draw = (1.0 - hs[t] **2) * dh

            dbh += draw
            dWxh += draw @ xs[t].T
            dWhh += draw @ hs[t - 1].T
            dhnext = self.Whh.T @ draw

        for grad in grads:
            np.clip(grad, -5, 5, out=grad)

        # AdaGrad: accumulate squared gradients for each parameter.
        for p, grad, cache in zip(
            self.parameters, grads, self.cache
        ):
            cache += grad * grad
            p -= learning_rate * grad / (np.sqrt(cache) + 1e-8)

        self.hprev = hs[len(inputs) -1 ].copy()
        self.position += len(inputs)
        return loss / max(1, len(inputs))

    def generate(self, prompt="S", length=200, temperature=0.8):
        if not prompt:
            prompt = self.chars[0]

        h = np.zeros((self.hidden_size, 1))
        output = prompt

        # Feed the prompt through the recurrent network.
        for char in prompt:
            ix = self.char_to_id.get(char, 0)
            x = np.zeros((self.vocab_size, 1))
            x[ix] = 1.0
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)

        ix = self.char_to_id.get(prompt[-1], 0)
        rng = np.random.default_rng()

        for _ in range(length):
            x = np.zeros((self.vocab_size, 1))
            x[ix] = 1.0
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)

            logits = (self.Why @ h + self.by).ravel()
            logits /= max(temperature, 0.05)
            p = softmax(logits)
            ix = int(rng.choice(self.vocab_size, p=p))
            output += self.id_to_char[ix]
        
        return output