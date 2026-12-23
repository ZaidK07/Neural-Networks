import numpy as np
import json
import random

EPOCHS = 50
LEARNING_RATE = 0.05
WINDOW_SIZE = 20
HIDDEN_NEURONS = 128

POSSIBLE_CHARS = ' abcdefghijklmnopqrstuvwxyz.'
TOTAL_NUM_CHARS = len(POSSIBLE_CHARS)
INPUT_DIMENSION = WINDOW_SIZE * TOTAL_NUM_CHARS

char_to_num_dict = {}
num_to_char_dict = {}

def populate_mapping_dicts():
    for index, character in enumerate(POSSIBLE_CHARS):
        char_to_num_dict[character] = index
        num_to_char_dict[index] = character

populate_mapping_dicts()

DATA_LIST = []

with open('train_data.json', 'r') as f:
    raw_sentences = json.loads(f.read())

for sentence in raw_sentences:
    sentence_with_end = sentence.lower() + "."
    padded_sentence = (" " * WINDOW_SIZE) + sentence_with_end

    for i in range(len(padded_sentence) - WINDOW_SIZE):
        input_chunk = padded_sentence[i : i + WINDOW_SIZE]
        target_char = padded_sentence[i + WINDOW_SIZE]

        if all(c in char_to_num_dict for c in input_chunk) and target_char in char_to_num_dict:
            DATA_LIST.append((input_chunk, target_char))

W1 = np.random.randn(INPUT_DIMENSION, HIDDEN_NEURONS) * 0.1
b1 = np.zeros(HIDDEN_NEURONS)

W2 = np.random.randn(HIDDEN_NEURONS, TOTAL_NUM_CHARS) * 0.1
b2 = np.zeros(TOTAL_NUM_CHARS)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)

def encode_input(text):
    signal = np.zeros(INPUT_DIMENSION)

    for position, character in enumerate(text):
        character_index = char_to_num_dict[character]
        neuron_index = (position * TOTAL_NUM_CHARS) + character_index
        signal[neuron_index] = 1.0

    return signal

def encode_target(character):
    signal = np.zeros(TOTAL_NUM_CHARS)
    signal[char_to_num_dict[character]] = 1.0
    return signal

def forward(x):
    z1 = np.dot(x, W1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, W2) + b2
    y_pred = softmax(z2)

    return z1, a1, z2, y_pred

def train():
    global W1, b1, W2, b2

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        random.shuffle(DATA_LIST)

        for input_chunk, target_char in DATA_LIST:
            x = encode_input(input_chunk)
            y_true = encode_target(target_char)

            z1, a1, z2, y_pred = forward(x)

            loss = -np.sum(y_true * np.log(y_pred + 1e-9))
            epoch_loss += loss

            error_output = y_pred - y_true

            dW2 = np.outer(a1, error_output)
            db2 = error_output

            error_hidden = np.dot(W2, error_output)

            dZ1 = error_hidden * relu_derivative(z1)

            dW1 = np.outer(x, dZ1)
            db1 = dZ1

            W2 -= LEARNING_RATE * dW2
            b2 -= LEARNING_RATE * db2
            W1 -= LEARNING_RATE * dW1
            b1 -= LEARNING_RATE * db1

        print(
            f"Epoch {epoch + 1}/{EPOCHS} ",
            f"Loss: {epoch_loss / len(DATA_LIST):.4f}"
        )

def generate_response(seed_text, generate_length=40):
    current_text = seed_text.lower()

    for _ in range(generate_length):
        window_text = current_text[-WINDOW_SIZE:]
        window_text = window_text.rjust(WINDOW_SIZE, ' ')

        x = encode_input(window_text)
        _, _, _, probabilities = forward(x)

        highest_prob_index = np.argmax(probabilities)
        next_char = num_to_char_dict[highest_prob_index]

        if next_char == ".":
            break

        current_text += next_char

    return current_text.strip()

print(f"Total training pairs generated: {len(DATA_LIST)}")
print("Starting training!")
train()
print("Training complete!\n")

while True:
    user = input("You (type a few letters to start): ")

    if user == 'exit' or user == 'quit':
        break

    print("Model: ", generate_response(user, generate_length=40))