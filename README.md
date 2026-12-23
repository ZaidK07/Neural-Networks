# Learning Neural Networks from Scratch

This repo follows my progress as I learn how neural networks work by building them from scratch in Python. Each step builds on what I learned in the previous one.

## Progress

### Step 1 — Linear Word-to-Word Model (`Step-1/opposite_model.py`)
- Pure Python (no NumPy).
- Single linear layer (`INPUT_DIMENSION × INPUT_DIMENSION`), no bias, no activation.
- One-hot encodes words and predicts target words using squared error.

### Step 2 — Non-Linear Character Model (`Step-2/non_linear_model.py`)
- NumPy, 3-layer MLP: input (`560`) → hidden (`128`, ReLU) → output (`28`, Softmax).
- Sliding context window (`WINDOW_SIZE = 20`) with one-hot character encoding.
- Cross-entropy loss, backpropagation, and greedy (`np.argmax`) character-by-character generation.

## Running the code

Open the folder for the step you want to try. For Step 2, install NumPy first with `python3 -m pip install numpy`.

```sh
python3 clean.py
```

Once training finishes, enter a word in Step 1 or a few letters in Step 2. Type `exit` or `quit` to stop.
