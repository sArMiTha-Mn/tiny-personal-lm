import os
from tinylm import LM

here = os.path.dirname(os.path.abspath(__file__))
lm = LM.load(here)
print("Model loaded. Ask a question (empty line to quit).")
while True:
    q = input("Question: ").strip()
    if not q:
        break
    print("Answer  :", lm.ask(q))
