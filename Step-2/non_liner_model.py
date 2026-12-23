import numpy as np
import json
import random


"""
Defining main variables
"""
EPOCHS = 70
LEARNING_RATE = 0.05
WINDOW_SIZE = 20 # model will look at 20 chars to guess the 21st/ (WE CAN CALL THIS CONTEXT WINDOW)
HIDDEN_NEURONS = 128

POSSIBLE_CHARS = ' abcdefghijklmnopqrstuvwxyz.' # here we will use '.' as a terminating token/character
TOTAL_NUM_CHARS = len(POSSIBLE_CHARS) # for this case it is 28/
INPUT_DIMENSION = WINDOW_SIZE * TOTAL_NUM_CHARS # for this case 20*28=560


"""
Populating mapping dictinaries for num to character and vice versa conversion.
"""
char_to_num_dict = {}
num_to_char_dict = {}

def populate_mapping_dicts():
    for index, character in enumerate(POSSIBLE_CHARS):
        char_to_num_dict[character] = index
        num_to_char_dict[index] = character

populate_mapping_dicts()


"""
Preparing data list from our raw sentence's corpus with pre-defined window's length
if window size = 4 then ->
input_chunk = "hell" :: output/target_character = "o" :: this will be our dataset
hence -> "hello"
we will use this recursively to generate full sentence until "." to end sentence
"""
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

"""
Output in DATA_LIST example:
[
    ('                         ', 'i'),
    ('                        i', ' '),
    ('                       i ', 'a'),
    ('                      i a', 'm'),
    ('                     i am', ' '),
    ('                    i am ', 'a'),
    ('                   i am a', 't'),
    ('                  i am at', ' '),
    ('                 i am at ', 'h'),
    ('                i am at h', 'o'),
    ('               i am at ho', 'm'),
    ('              i am at hom', 'e'),
    ('             i am at home', '.'),
]
"""

"""
Getting randon weights and biases for our neuron layers.
Now here we took 2 weight/bias pairs because there are 3 layers in total;
o o o  <- input layer (560 in this case)
 o o   <- hidden layer (128 in this case)
o o o  <- output layer (28 total possible characters in this case)

now the layers are 3 and the weight/bias pairs are 2 ;
it is because the weight/bias live between the connection of layers and not the layers themselves.

Input layer has no weights or bias ; it just holds your raw encoded input numbers.
Hidden layer gets W1, b1.
Output layer gets W2, b2.
"""
WEIGHTS_1 = np.random.randn(INPUT_DIMENSION, HIDDEN_NEURONS) * 0.1
bias_1 = np.zeros(HIDDEN_NEURONS)

WEIGHTS_2 = np.random.randn(HIDDEN_NEURONS, TOTAL_NUM_CHARS) * 0.1
bias_2 = np.zeros(TOTAL_NUM_CHARS)


"""
Defining ReLU and Softmax Functions
ReLU = if number is -ve make it 0 if +ve pass it through as it is <- this introduces non-linearity
"""
def relu(z):
    # here z is a vector/list of numbers
    result = np.zeros(len(z)) # creating an empty/zero array
    # looping through z array & replace value with 0 if negative or else keep it as it is if positive
    # this is just what ReLU(Rectified Linear Unit) is
    for i in range(len(z)):
        if z[i] > 0:
            result[i] = z[i]
        else:
            result[i] = 0.0
    return result # now return back the new Non-Linear vector


"""
this function will be used to determine if the weights of a particular neuron should be updated or not
it will see if value is greater than 0 so positive so weight should be updated(so 1 in output array).
if value is less than 0 means it will become zero in ReLU so no need to update weight(so 0 in output array).

0 & -ve get '0' in output is because since they had 0 as value they do not contribute for that output so their weights must not be changed
"""
def relu_derivative(z):
    # again here z is same array
    result = np.zeros(len(z))

    for i in range(len(z)):
        if z[i] > 0:
            result[i] = 1.0
        else:
            result[i] = 0.0

    # returning an array representing weights should be updated or not
    return result


"""
softmax is a function that will take all the raw values of the output layer and convert them into
probabilities that will add upto 1.0(100%)

example output vector -> [2, 1, 0]
maximum = 2 ; hence shifted vector -> [0, -1, -2]
e ** shifted_number -> [1.000, 0.368, 0.135]
total = 1.000 + 0.368 + 0.135 = 1.503
divide everything by '1.503' -> [0.665, 0.245, 0.090] <- 66.5%, 24.5%, 9.0% (adds to 100%)
"""
def softmax(numbers):
    e = 2.71828 # Euler's number
    maximum = max(numbers)

    exponentials = []
    for number in numbers:
        shifted_number = number - maximum
        exponential = e ** shifted_number
        exponentials.append(exponential)

    total = sum(exponentials)

    probabilities = []
    for exponential in exponentials:
        probability = exponential / total
        probabilities.append(probability)

    return np.array(probabilities)


"""
now the signal is the vector which will contain the numeric encoded version of the input 'TEXT'

we take its length as INPUT_DIMENSION is because to represent the 20 character's context window, each
character needs its own 28 character vector to represent each character in this input vector

so in the end the output signal will be containing the representaion of 'text' string into the numerical form
"""
def encode_input(text):
    signal = np.zeros(INPUT_DIMENSION)

    for position, character in enumerate(text):
        # position variable here is the index of the character in the text string
        character_index = char_to_num_dict[character] # this is just the number that represents each charater ex; b=2
        neuron_index = (position * TOTAL_NUM_CHARS) + character_index
        # neuron_index variable is finding index of neuron to switch on to numerically represent that character
        signal[neuron_index] = 1.0

    return signal


"""
here the signal variable is of the length of output_layer (28 for this case).

so like any input from all possible characters will give, in output its numerical version turned on in the
28 length output array.

this is used to just get the numerical version in vector form of the character provided
"""
def encode_target(character):
    signal = np.zeros(TOTAL_NUM_CHARS)
    signal[char_to_num_dict[character]] = 1.0
    return signal


"""
this ia a forward function which takes in input, the encoded input_vector through
the network's weight/bias to get a prediction.

x = [] <- of length INPUT_DIMENSION

the 'x' vector is dot product with W1, adds bias b1 (outputs 128 scores {128=num_of_hidden_neurons}) then applies ReLU,
moves onto next layer ; then again dot product previous output by W2 and adds bias b2 (outputs 28 raw scores{28=num_possible_output})
then we pass those 28 raw values through the softmax to get the probability distribution summing upto 1.0

then we return raw_values_1, activated_values_1, raw_values_2, y_pred because those values will be needed
for the backpropagation during training.
"""
def forward(x):
    raw_values_1 = np.dot(x, WEIGHTS_1) + bias_1
    activated_values_1 = relu(raw_values_1)

    raw_values_2 = np.dot(activated_values_1, WEIGHTS_2) + bias_2
    y_pred = softmax(raw_values_2)

    return raw_values_1, activated_values_1, raw_values_2, y_pred


"""
this is the main function where we will train the model with our prepared data.
---
"Calculating Loss" -> loss = -np.sum(y_true * np.log(y_pred + 1e-9))

y_pred + 1e-9 -> this prevents from the np.log being 0 as that would be infinity and crash so adding this
small number dosent really change anything but prevents crashes.

we take np.log because it HEAVILY punishes more/confident wrong outputs. we could use 1-probability but that
would not punish wrong answers severaly to prevent them from happening by model

we multiply the output of np.log with y_true vector so that the wrong prediction scores become zero ([0, 0, 1]*[-1.61, -1.20, -0.69]=[0, 0, -0.69])
this removes all wrong scores and only keeps the correct score in the output.

then we sum the outputs into 1 number with np.sum (0 + 0 + (-0.69) = -0.69)
and then we put a - sign so the effect is inverted and more number(more error) is bad, and less error is better.
---
error_output -> error_output = y_pred - y_true
y_pred = [0.2, 0.3, 0.5]
y_true = [0.0, 0.0, 1.0]
error_output = [+0.2, +0.3, -0.5]
+ -> tells model that you guesses too high for that
- -> tells model that you guessed too low for that
---
loss variable vs error_output ;
loss is only used to see for us like just show 1 number kind of as a progress bar
but the error_output is the main vector which will be used for backpropagation and main training
"""
def train():
    global WEIGHTS_1, bias_1, WEIGHTS_2, bias_2

    for epoch in range(EPOCHS):
        epoch_loss = 0.0 # initial loss per epoch set to zero

        random.shuffle(DATA_LIST)
        # shuffuling the DATA_LIST to make sure that the model when it update weights during training it dosent
        # just face 1 type of sentence again and again and pulls hard toward it and then repeats same for next sentence.
        # by shuffle we make sure it faces proper data randomly so it learns everything properly

        for input_chunk, target_char in DATA_LIST:
            x = encode_input(input_chunk) # encoding the input for training into numerical vector
            y_true = encode_target(target_char) # fecthing the y_true is getting numerical vector of target output

            raw_values_1, activated_values_1, raw_values_2, y_pred = forward(x) # here we sent 1 pair from training DATA_LIST to feed-forward from the model

            loss = -np.sum(y_true * np.log(y_pred + 1e-9)) # calculating the loss/deviation from the true/required value
            # to see how exactly loss is calculates see the comment above this train() function
            epoch_loss += loss # summing the current loss into the above epoch_loss

            error_output = y_pred - y_true # here we calculate the deviation/error of model output vs true value

            # here np.outer will just multiply both activated_values_1 & error_output to get a matrix
            # and that matrix will be same size as our WEIGHTS_2 so we can apply it there (backpropagate)
            adjust_weight_2 = np.outer(activated_values_1, error_output)
            adjust_bias_2 = error_output # the error vector(1D matrix) will be used to update bias_2

            error_hidden = np.dot(WEIGHTS_2, error_output)
            # we take dot product of WEIGHTS_2 & error_output because we want to see how wrong each hidden neuron was.
            # Bigger weight between a hidden neuron and an output = more blame passed back along that wire.

            adjust_raw_values_1 = error_hidden * relu_derivative(raw_values_1)
            # relu_derivative(raw_values_1) outputs 1.0 if the raw value was > 0, else 0.0
            # relu_derivative([0.5, -0.3]) = [1.0, 0.0]
            """ Example ->
            error_hidden = np.array([-0.23, +0.41, -0.10, +0.55])
            mask         = np.array([ 1.0,   0.0,   1.0,   0.0 ])  # relu_derivative(raw_values_1)

            index 0:  -0.23 * 1.0  =  -0.23
            index 1:  +0.41 * 0.0  =   0.00
            index 2:  -0.10 * 1.0  =  -0.10
            index 3:  +0.55 * 0.0  =   0.00

            adjust_raw_values_1 = [-0.23, 0.0, -0.10, 0.0]

            This is done so that we can filter out neurons to correct who contributed to error.
            so the ones that did not contribute to output and got 0 by ReLU no need to update those
            """

            adjust_weight_1 = np.outer(x, adjust_raw_values_1)
            # this is weight adjust same concept as above adjust_weight_2
            adjust_bias_1 = adjust_raw_values_1
            # this is the adjusted raw values we earlier got in above comment for adjust_raw_values_1

            """
            Now here we will update the actual weight matrices and bias vectors
            ---
            first we multiplied with LEARNING_RATE (0.05 in this case) is because we do not want model to
            drastically overcorrect with just 1 sample. we must keep it steady and in-control.
            ---
            now we used -= instead of += or any other form is because since we calculated the errors we must
            make it inverse. so like moving opposite of error. if error -ve raise it and for +ve lower it.
            ---
            and then we just add/subtract the values in the weight matrices & bias vectors completing backpropagation
            """
            WEIGHTS_2 -= LEARNING_RATE * adjust_weight_2
            bias_2 -= LEARNING_RATE * adjust_bias_2
            WEIGHTS_1 -= LEARNING_RATE * adjust_weight_1
            bias_1 -= LEARNING_RATE * adjust_bias_1

        print(
            f"Epoch {epoch + 1}/{EPOCHS} ",
            f"Loss: {epoch_loss / len(DATA_LIST):.4f}"
        )


"""
This function will be used to get output by looping on the input token-by-token till we get output
currently it has a cap (generate_length=40 in this case) so that the output stays within limits
"""
def generate_response(seed_text, generate_length=40):
    current_text = seed_text.lower()

    for _ in range(generate_length):
        window_text = current_text[-WINDOW_SIZE:]
        # cropping the input text to fit our context WINDOW_SIZE (20 in this case)
        window_text = window_text.rjust(WINDOW_SIZE, ' ')
        # here we will pad the left side of sentence with spaces (as in training data) until the length is equal to our WINDOW_SIZE

        numerical_input = encode_input(window_text) # encoding the input into numerical form that model accepts
        # numerical_input = encode_input(window_text) → turns window_text into the 560-length 0.0/1.0 vector.
        _, _, _, probabilities = forward(numerical_input) # here probabilities variable is y_pred from above
        # here the forward function just goes through our model and gives us the prediction output
        # and the 1st 3 values from forward function we dont use here so just throw away (assign _)

        highest_prob_index = np.argmax(probabilities) # this will find the INDEX of highest probability character
        next_char = num_to_char_dict[highest_prob_index] # turning the above numerical index into the character

        if next_char == ".":
            break
            # we just break the loop and call sentence/prediction over once we encounter '.' since we used '.'
            # as our termination token for model

        current_text += next_char
        # this will just append the characters model predicts into current text to make a proper sentence

    return current_text.strip() # return the model predicted sentence


"""
Starting the training & printing the logs till model is trained
"""
print(f"Total training pairs generated: {len(DATA_LIST)}")
print("Starting training!")
train()
print("Training complete!\n")


"""
this is just a loop where user can chat and test out model predictions by giving an input and seeing the output
and we terminate the loop at 'exit' or 'quit' input.
"""
while True:
    user = input("You (type a few letters to start): ")

    if user == 'exit' or user == 'quit':
        break

    print("Model: ", generate_response(user, generate_length=40))