** Digitclassifying Neural networks in different Tiers ** 

For learing i built multiple fully-connected neural network that read a 28x28 MNIST image of a digit and predict which digit (0-9) it shows.

The pipeline is always the same five steps:

1. **Data** - load images, convert them to tensors
2. **Model** - define the layers
3. **Loss + optimizer** - define "how wrong" and "how to improve"
4. **Train** - loop over the data, adjust the weights
5. **Evaluate** - measure accuracy on data the model never saw