# Multi-Digit Recognition (CRNN + CTC)

Recognizes five-digit sequences built by concatenating MNIST digits, with random gaps and augmentation for the training set. The model is a CNN followed by bidirectional LSTM layers, trained with CTC loss.

## Results (5,000 test images)

| Metric | Score |
|---|---|
| Exact-match accuracy (all 5 digits correct) | 0.9822 |
| Mean per-digit accuracy | 0.9964 |
| Macro F1 | 0.9964 |

Notebook: `multi_digit_mnist_crnn.ipynb`. A GPU is recommended.
