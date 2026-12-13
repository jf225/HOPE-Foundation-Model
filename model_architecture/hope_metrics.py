# Accuracy and F1 for the classification results


import torch


def accuracy(predictions, y):
    # Percent of predictions that match the true class
    predictions, y = torch.as_tensor(predictions), torch.as_tensor(y)
    return 100 * (predictions == y).float().mean().item()


def f1_scores(predictions, y, num_classes):
    # F1 for each class, averaged two ways
    # macro counts every class the same, weighted counts each class by how many test series it has
    predictions, y = torch.as_tensor(predictions), torch.as_tensor(y)
    scores, sizes = [], []

    for c in range(num_classes):
        true_positive = ((predictions == c) & (y == c)).sum().item()
        false_positive = ((predictions == c) & (y != c)).sum().item()
        false_negative = ((predictions != c) & (y == c)).sum().item()

        # A class missing from both the predictions and the test set scores 0 here, where
        # scikit-learn would leave it out, but every UCR dataset has all its classes in the test set
        counted = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / counted if counted else 0.0)
        sizes.append((y == c).sum().item())

    macro = sum(scores) / num_classes
    weighted = sum(score * size for score, size in zip(scores, sizes)) / len(y)
    return macro, weighted
