from pathlib import Path
from brain.rnn import CharRNN

text  = Path("data/seed.txt").read_text(encoding="utf-8")
text = text * 100

model = CharRNN(text, hidden_size=32)

for step in range(2000):
    loss = model.train_chunk(length=40)

    if step % 100 == 0:
        print(f"step={step:4d} loss={loss:.4f}")

print("\nGenerated sample\n")
print(model.generate(prompt="Sakha", length=250))

Path("checkpoints").mkdir(exist_ok=True)