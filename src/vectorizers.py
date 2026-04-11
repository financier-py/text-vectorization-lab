import numpy as np


def get_sentence_vec(text, model):
    words = text.split()
    vecs = [model.wv[w] for w in words if w in model.wv]

    if not vecs:
        return np.zeros(model.vector_size)

    return np.mean(vecs, axis=0)


def batch_vectorize(texts, model):
    return np.array([get_sentence_vec(sentence, model) for sentence in texts])
