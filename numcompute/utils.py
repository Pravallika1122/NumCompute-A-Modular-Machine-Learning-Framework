import numpy as np

##
# Euclidean distance
##
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2, axis=-1))

##
# Manhanttan distance
##
def manhattan_distance(a, b):
    return np.sum(np.abs(a - b), axis=-1)

##
# Logsum exponential
##
def logsumexp(x, axis=None):
    m = np.max(x, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))

##
# Softmax optimization
##
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(x)
    return exps / np.sum(exps, axis=axis, keepdims=True)
##
# Sigmoid function
##
def sigmoid(x):
    sm = 1 + np.exp(-x)
    return 1 / sm

##
# Iterate by batch
##
def batch_iterator(X, batch_size):
    for i in range(0, len(X), batch_size):
        yield X[i:i+batch_size]

##
# Return Top K-indexed values
##
def topk_indices(arr, k):
    idx = np.argpartition(arr, -k)[-k:]
    return idx[np.argsort(arr[idx])[::-1]]