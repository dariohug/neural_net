# Digit classifying neural networks in tiers

I want to learn how a neural network is actually written. Not just once, but in
several different ways, from "the framework does it for me" down to "I do it
myself".

To compare the methods I need one task that never changes. I picked the classic
digit problem. Every notebook reads a 28x28 MNIST image and predicts which digit
(0 to 9) it shows. Same data, same architecture, same result. Only the way of
writing it changes.

## The pipeline

Every level walks through the same five steps:

1. **Data** load images, convert them to tensors
2. **Model** define the layers
3. **Loss + optimizer** define "how wrong" and "how to improve"
4. **Train** loop over the data, adjust the weights
5. **Evaluate** measure accuracy on data the model never saw

## The levels

Each level hands you less and asks more of you. So they get harder, and more
interesting.

**Level 1: TensorFlow / Keras** (`01_tensorflow.ipynb`)
Turned out to be really easy. You list the layers, call `compile()`, call
`fit()`, done. Keras writes the training loop for you. Good starting point,
because you see the shape of the whole thing before worrying about details.

**Level 2: PyTorch** (`02_pytorch.ipynb`)
Same network, but the training loop is yours. Reset the gradients, forward pass,
compute the loss, backpropagate, update the weights. You also handle the device
and switch the model between train and eval mode. More code, and you learn what
`fit()` was doing all along.

**Level 3: numpy** (`03_numpy.ipynb`)
No framework at all. The forward pass is matrix multiplications we write out. The
gradients are derived by hand, so no autograd. Adam is fifteen lines of our own
code. A numeric gradient check confirms the derivatives are right. Slower than the
other two, same accuracy.

**Level 4: own autograd** (`04_autograd.ipynb`)
We build the tape PyTorch calls autograd, then run the same network on it. Each
operation stores its inputs and knows its own derivative. The forward pass records
a graph as a side effect, `backward()` sorts it and walks it in reverse. Five
operations are enough for the whole network, and the hand derived backward pass
from level 3 disappears.

Next up: convolutions. Four levels in, the accuracy has not moved, because the
architecture never changed. That is what made the comparison fair. A CNN is where
the number finally moves.

## Setup

The model is a multi-layer perceptron, 784 -> 128 -> 64 -> 10, with dropout
between the hidden layers. 109,386 parameters. Roughly 97.5% test accuracy after
5 epochs.

```
python download_data.py     # downloads MNIST into ./data, shared by all notebooks
```
