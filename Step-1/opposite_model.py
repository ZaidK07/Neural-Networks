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

# this is amount of total neurons
INPUT_DIMENSION = MAX_LEN_DATA * TOTAL_NUM_CHARS

"""
Main variables configured
"""

# we will make dicts mapping characters to numbers & vice versa for easier encoding and decoding
char_to_num_dict = {}
num_to_char_dict = {}

def populate_mapping_dicts():
    for index, character in enumerate(POSSIBLE_CHARS):
        char_to_num_dict[character] = index
        num_to_char_dict[index] = character

# run this populate_mapping_dicts functions before anything
populate_mapping_dicts()


# initial model weights will be random numbers.
# the weights we need are in the form of matrix of dimention: INPUT_DIMENSION X INPUT_DIMENSION
# this is because every neuron will  connect to every other neuron
model_weights = []

for input_neuron in range(INPUT_DIMENSION):
    new_row = []

    for output_neuron in range(INPUT_DIMENSION):
        new_weight = random.uniform(-0.1, 0.1)
        new_row.append(new_weight)

    model_weights.append(new_row)

"""
Model weights now look something like this(for 3 dimension input layer):
[ 0 , 0 , 0 ]
[ 0 , 0 , 0 ]
[ 0 , 0 , 0 ]
"""

# now model weights are filled with random numbers to technically it will work & output gibberish
# but we will need to train it to get used to the patterns we want it to


"""
now we make a function that encodes text & converts into a signal/vector/number
that neural network can understand
"""

def encode(text):
    signal = [0] * INPUT_DIMENSION

    text = text.lower()

    for position, character in enumerate(text[:MAX_LEN_DATA]):
        # this MAX_LEN_DATA ensures if input is larger than the Max length of our data it
        # truncates it and so neural network doesn't crash
        if character not in char_to_num_dict:
            continue

        character_index = char_to_num_dict[character]

        neuron_index = (position * TOTAL_NUM_CHARS) + character_index

        signal[neuron_index] = 1.0
        # we set that position in the signal to 1.0 to indicate the character is present in that position

    return signal

# now decode function almost same concept as the encode function but just reverse ;)

def decode(signal):
    text = ""

    for position in range(MAX_LEN_DATA):
        start = position * TOTAL_NUM_CHARS # sample ans for 0: 0 * 3 = 0
        end = start + TOTAL_NUM_CHARS

        required_block = signal[start:end] # sample: [0.1, 0.0, 0.9]

        highest_probability_value = max(required_block)
        highgest_probability_index = required_block.index(highest_probability_value)

        text += num_to_char_dict[highgest_probability_index]

    return text.strip()


"""
Now we will make a forward function that will mix the signal which is "x" in our case with
the weights(which will be trained later on) and output a probability matrix with the same
dimension as our main INPUT_DIMENSION vector which we can later decode using above function

NOTE: this function is a bit complicated so there will be elaboration in readme file!
"""

def forward(signal_vector):
    output_vector = [0.0] * INPUT_DIMENSION
    # this is just a raw all 0 output vector same as our input dimensions

    """
    we are doing this because we will now take each output neuron and calculate a
    sum of all input neurons multiplied by respective weights. This generates a list of
    raw scores (logits) for each character position, where the highest score represents
    the predicted character my our model
    """
    for output_neuron in range(INPUT_DIMENSION):
        accumulated_value = 0.0

        for input_neuron in range(INPUT_DIMENSION):
            accumulated_value += (
                signal_vector[input_neuron] * model_weights[input_neuron][output_neuron]
            )

        output_vector[output_neuron] = accumulated_value
        # here we set the accumulated value of all input neurons to a particular output neuron

    # now at the end when all output neurons have been assigned weighted sum now we return output vector
    return output_vector

# now the train function wooho :O

"""
Here:
    x will be our encoded value for input word,
    y_true will be encoded actual valvue from output word in dataset,
    y_pred will be the encoded value by model
"""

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
                    """--> this value right here "x[input_neuron]" shows us that in the input vector it is
                    either 1 or 0 so did it contribute to this output or not. if 0 weight change will
                    be none and it is it 1 weight change will be learning_rate * error """

        print(
            f"Epoch {epoch + 1}/{EPOCHS} ",
            f"Loss: {epoch_loss:.4f}"
        )


def predict(input_text):
    encoded_input = encode(input_text)
    model_prediction = forward(encoded_input)

    decoded_model_response = decode(model_prediction)
    return decoded_model_response


"""
Now all of the functions and everything is set up now we just have to call them and use them ;)
"""

print("Starting training!")
train()
print("Training complete!\n")


while True:
    user = input("You: ")

    if user == 'exit' or user == 'quit':
        break

    print("Model: ", predict(user))