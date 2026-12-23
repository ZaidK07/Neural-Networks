# Learning Neural Networks from Scratch

This repo follows my progress as I learn how neural networks work by building them from scratch in Python. Each step builds on what I learned in the previous one.

## Progress

- **Step 1** — I started with a model that learns pairs of opposite words, like `hot` and `cold`, using plain Python.
- **Step 2** — I added a hidden layer with ReLU and started using NumPy. The model learns to generate text by predicting one character at a time from the previous 20 characters.

## Running the code

Open the folder for the step you want to try. For Step 2, install NumPy first with `python3 -m pip install numpy`.

```sh
python3 clean.py
```

Once training finishes, enter a word in Step 1 or a few letters in Step 2. Type `exit` or `quit` to stop.
