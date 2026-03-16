"""
=============================================================
  Word2Vec from Scratch in PyTorch
  Implements: Skip-Gram with Negative Sampling (SGNS)
=============================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import numpy as np
import random
import re

# ─────────────────────────────────────────────
# 1.  CORPUS
# ─────────────────────────────────────────────
CORPUS = """
The king loves the queen. The queen loves the king.
The king rules the kingdom. The queen rules the kingdom.
The man is brave. The woman is brave.
The dog runs fast. The cat runs fast.
Paris is the capital of France. Berlin is the capital of Germany.
France and Germany are in Europe. Paris and Berlin are in Europe.
The boy plays football. The girl plays football.
Machine learning is a subset of artificial intelligence.
Deep learning uses neural networks. Neural networks learn from data.
Word embeddings capture semantic meaning of words.
Similar words have similar vector representations.
""".lower()


# ─────────────────────────────────────────────
# 2.  TOKENIZER & VOCABULARY
# ─────────────────────────────────────────────
def tokenize(text):
    return re.findall(r'\b[a-z]+\b', text)

def build_vocab(tokens, min_count=1):
    counter = Counter(tokens)
    vocab   = {w for w, c in counter.items() if c >= min_count}
    w2i     = {w: i for i, w in enumerate(sorted(vocab))}
    i2w     = {i: w for w, i in w2i.items()}
    return w2i, i2w, counter

tokens     = tokenize(CORPUS)
w2i, i2w, freq = build_vocab(tokens)
VOCAB_SIZE = len(w2i)
print(f"Vocabulary size : {VOCAB_SIZE}")
print(f"Sample vocab    : {list(w2i.keys())[:10]}")


# ─────────────────────────────────────────────
# 3.  DATASET  — Skip-Gram pairs
#
#   Sentence : "the king loves the queen"
#   Window=2, center="king"
#   Pairs    : (king→the), (king→loves), (king→the)
# ─────────────────────────────────────────────
class SkipGramDataset(Dataset):
    def __init__(self, tokens, w2i, window_size=2):
        self.pairs = []
        ids = [w2i[t] for t in tokens if t in w2i]
        for i, center in enumerate(ids):
            lo = max(0, i - window_size)
            hi = min(len(ids), i + window_size + 1)
            for j in range(lo, hi):
                if j != i:
                    self.pairs.append((center, ids[j]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        center, context = self.pairs[idx]
        return torch.tensor(center), torch.tensor(context)

dataset    = SkipGramDataset(tokens, w2i, window_size=2)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
print(f"Training pairs  : {len(dataset)}")


# ─────────────────────────────────────────────
# 4.  MODEL
#
#   Two embedding tables:
#     • embedding_in  : "center word"  embeddings
#     • embedding_out : "context word" embeddings
#
#   Forward pass for ONE (center, context) pair:
#     score = dot( embed_in[center], embed_out[context] )
#
#   Negative Sampling Loss:
#     L = -log σ(score_pos) - Σ log σ(-score_neg)
# ─────────────────────────────────────────────
class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding_in  = nn.Embedding(vocab_size, embed_dim)
        self.embedding_out = nn.Embedding(vocab_size, embed_dim)
        # Initialise small random weights
        nn.init.uniform_(self.embedding_in.weight,  -0.1, 0.1)
        nn.init.uniform_(self.embedding_out.weight, -0.1, 0.1)

    def forward(self, center, context, negatives):
        """
        center    : (B,)        — center word indices
        context   : (B,)        — positive context indices
        negatives : (B, K)      — K negative sample indices

        Returns scalar loss.
        """
        v_center  = self.embedding_in(center)               # (B, D)
        v_context = self.embedding_out(context)             # (B, D)
        v_neg     = self.embedding_out(negatives)           # (B, K, D)

        # Positive score
        pos_score = torch.sum(v_center * v_context, dim=1) # (B,)
        pos_loss  = torch.log(torch.sigmoid(pos_score) + 1e-10)

        # Negative scores
        neg_score = torch.bmm(v_neg, v_center.unsqueeze(2)).squeeze(2)  # (B, K)
        neg_loss  = torch.sum(torch.log(torch.sigmoid(-neg_score) + 1e-10), dim=1)

        return -torch.mean(pos_loss + neg_loss)

    def get_embeddings(self):
        """Return the trained input embeddings as a numpy array."""
        return self.embedding_in.weight.detach().numpy()


# ─────────────────────────────────────────────
# 5.  NEGATIVE SAMPLER
#
#   Words are sampled proportional to freq^(3/4)
#   (Mikolov et al., 2013 trick — punishes common words)
# ─────────────────────────────────────────────
def build_noise_dist(w2i, freq, power=0.75):
    weights = np.zeros(len(w2i))
    for w, i in w2i.items():
        weights[i] = freq.get(w, 0) ** power
    weights /= weights.sum()
    return weights

noise_dist = build_noise_dist(w2i, freq)

def sample_negatives(batch_size, n_neg, noise_dist, vocab_size):
    return torch.tensor(
        np.random.choice(vocab_size, size=(batch_size, n_neg), p=noise_dist),
        dtype=torch.long
    )


# ─────────────────────────────────────────────
# 6.  TRAINING LOOP
# ─────────────────────────────────────────────
EMBED_DIM  = 50
N_NEG      = 5       # negative samples per positive
EPOCHS     = 80
LR         = 0.01

model     = Word2Vec(VOCAB_SIZE, EMBED_DIM)
optimizer = optim.Adam(model.parameters(), lr=LR)

print("\n─── Training ───")
for epoch in range(1, EPOCHS + 1):
    total_loss = 0
    for center, context in dataloader:
        negatives = sample_negatives(len(center), N_NEG, noise_dist, VOCAB_SIZE)
        loss      = model(center, context, negatives)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch % 10 == 0:
        avg = total_loss / len(dataloader)
        print(f"  Epoch {epoch:3d}/{EPOCHS}  |  Loss: {avg:.4f}")


# ─────────────────────────────────────────────
# 7.  QUERYING THE EMBEDDINGS
# ─────────────────────────────────────────────
embeddings = model.get_embeddings()   # shape: (VOCAB_SIZE, EMBED_DIM)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def most_similar(word, top_n=5):
    if word not in w2i:
        return f"'{word}' not in vocabulary"
    idx = w2i[word]
    vec = embeddings[idx]
    sims = []
    for w, i in w2i.items():
        if w == word:
            continue
        sims.append((w, cosine_similarity(vec, embeddings[i])))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:top_n]

def word_analogy(a, b, c):
    """
    Answers: a is to b as c is to ?
    Classic example: king - man + woman ≈ queen
    vector(b) - vector(a) + vector(c)
    """
    if any(w not in w2i for w in [a, b, c]):
        return "One or more words not in vocabulary"
    target = embeddings[w2i[b]] - embeddings[w2i[a]] + embeddings[w2i[c]]
    sims   = []
    for w, i in w2i.items():
        if w in {a, b, c}:
            continue
        sims.append((w, cosine_similarity(target, embeddings[i])))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:3]


# ─────────────────────────────────────────────
# 8.  RESULTS
# ─────────────────────────────────────────────
print("\n─── Most Similar Words ───")
for query in ["king", "france", "learning"]:
    results = most_similar(query, top_n=4)
    print(f"\n  '{query}' →")
    for word, score in results:
        print(f"      {word:<15} {score:.3f}")

print("\n─── Word Analogies ───")
# king - man + woman = ?
result = word_analogy("man", "king", "woman")
print(f"\n  king - man + woman = ?")
for word, score in result:
    print(f"      {word:<15} {score:.3f}")

# france - paris + berlin = ?
result = word_analogy("paris", "france", "berlin")
print(f"\n  france - paris + berlin = ?")
for word, score in result:
    print(f"      {word:<15} {score:.3f}")

print("\n─── Embedding shape ───")
print(f"  {VOCAB_SIZE} words × {EMBED_DIM} dimensions = {embeddings.shape}")
print("\n✅ Word2Vec training complete!")
