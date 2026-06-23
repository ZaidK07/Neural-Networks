import random
import json


EPOCHS = 50
LEARNING_RATE = 0.2
POSSIBLE_CHARS = ' abcdefghijklmnopqrstuvwxyz'
TOTAL_NUM_CHARS = len(POSSIBLE_CHARS)

with open('data.json', 'r') as f:
    DATA_LIST = json.loads(f.read())


MAX_LEN_DATA = 0
for input_word, output_word in DATA_LIST:
    if len(input_word) > MAX_LEN_DATA:
        MAX_LEN_DATA = len(input_word)
    if len(output_word) > MAX_LEN_DATA:
        MAX_LEN_DATA = len(output_word)

INPUT_DIMENSION = MAX_LEN_DATA * TOTAL_NUM_CHARS


char_to_num_dict = {}
num_to_char_dict = {}

def populate_mapping_dicts():
    for index, character in enumerate(POSSIBLE_CHARS):
        char_to_num_dict[character] = index
        num_to_char_dict[index] = character

populate_mapping_dicts()


model_weights = []

for input_neuron in range(INPUT_DIMENSION):
    new_row = []

    for output_neuron in range(INPUT_DIMENSION):
        new_weight = random.uniform(-0.1, 0.1)
        new_row.append(new_weight)

    model_weights.append(new_row)


def encode(text):
    signal = [0] * INPUT_DIMENSION

    text = text.lower()

    for position, character in enumerate(text[:MAX_LEN_DATA]):
        if character not in char_to_num_dict:
            continue

        character_index = char_to_num_dict[character]

        neuron_index = (position * TOTAL_NUM_CHARS) + character_index

        signal[neuron_index] = 1.0

    return signal


def decode(signal):
    text = ""

    for position in range(MAX_LEN_DATA):
        start = position * TOTAL_NUM_CHARS
        end = start + TOTAL_NUM_CHARS

        required_block = signal[start:end]

        highest_probability_value = max(required_block)
        highgest_probability_index = required_block.index(highest_probability_value)

        text += num_to_char_dict[highgest_probability_index]

    return text.strip()


def forward(signal_vector):
    output_vector = [0.0] * INPUT_DIMENSION

    for output_neuron in range(INPUT_DIMENSION):
        accumulated_value = 0.0

        for input_neuron in range(INPUT_DIMENSION):
            accumulated_value += (
                signal_vector[input_neuron] * model_weights[input_neuron][output_neuron]
            )

        output_vector[output_neuron] = accumulated_value

    return output_vector


def train():
    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for input_word, target_word in DATA_LIST:
            x = encode(input_word)
            y_true = encode(target_word)

            y_pred = forward(x)

            for output_neuron in range(INPUT_DIMENSION):
                error = (
                    y_pred[output_neuron] - y_true[output_neuron]
                )

                epoch_loss += error * error

                for input_neuron in range(INPUT_DIMENSION):
                    model_weights[input_neuron][output_neuron] -= (
                        LEARNING_RATE * error * x[input_neuron]
                    )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} ",
            f"Loss: {epoch_loss:.4f}"
        )


def predict(input_text):
    encoded_input = encode(input_text)
    model_prediction = forward(encoded_input)

    decoded_model_response = decode(model_prediction)
    return decoded_model_response


print("Starting training!")
train()
print("Training complete!\n")


while True:
    user = input("You: ")

    if user == 'exit' or user == 'quit':
        break

    print("Model: ", predict(user))