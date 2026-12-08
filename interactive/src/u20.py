# %% setup | Imports, the messages and a pretrained vocabulary
import re, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

torch.manual_seed(0); torch.set_num_threads(1)
sms = pd.read_csv("data/sms_spam.csv")
sms["spam"] = (sms["label"] == "spam").astype(int)
train_pool, test = train_test_split(sms, test_size=0.25, stratify=sms["spam"], random_state=0)
train_pool, validation = train_test_split(train_pool, test_size=0.2, stratify=train_pool["spam"], random_state=0)

glove = np.load("data/glove50_sms.npz")                    # pretrained on 6 billion words of Wikipedia and news text
row = {word: i + 1 for i, word in enumerate(glove["words"])}                     # row 0 stands for every unknown token
pretrained = torch.tensor(np.vstack([np.zeros((1, 50)), glove["vectors"]]), dtype=torch.float32)
tokens = lambda text: re.findall(r"[a-z]+|\d+|[£$!?]", text.lower())
def encode(texts, length=40):
    ids = np.zeros((len(texts), length), dtype=np.int64)
    for i, text in enumerate(texts):
        t = [row.get(token, 0) for token in tokens(text)][:length]
        ids[i, :len(t)] = t
    return torch.tensor(ids), torch.tensor([[1.0] * min(len(tokens(text)), length) + [0.0] * (length - min(len(tokens(text)), length)) for text in texts])
encoded = {name: encode(frame["text"].tolist()) for name, frame in (("validation", validation), ("test", test))}
print(f"{len(train_pool)} messages to draw labelled examples from, {len(validation)} for validation, {len(test)} for the final test; {test.spam.mean():.1%} spam")
print(f"pretrained vectors for {len(row):,} words, 50 numbers each; nearest to 'prize':",
      [glove["words"][i] for i in np.argsort(-(glove["vectors"] @ glove["vectors"][row["prize"] - 1]) / np.linalg.norm(glove["vectors"].astype(float), axis=1))[1:6]])

# %% model | One network, four ways to train it
class SpamNet(nn.Module):
    """mean of the word vectors of a message -> small network -> one score"""
    def __init__(self, mode, rank=4):
        super().__init__()
        self.mode, vocabulary = mode, len(pretrained)
        self.embedding = nn.Embedding(vocabulary, 50)
        if mode == "scratch": nn.init.normal_(self.embedding.weight, std=0.3)     # no pretraining: random vectors
        else: self.embedding.weight.data.copy_(pretrained)                        # start from the pretrained vectors
        if mode in ("probe", "lora"): self.embedding.weight.requires_grad = False # frozen: the optimiser will not touch them
        if mode == "lora":                                                        # low-rank update: vectors + A @ B
            self.A = nn.Parameter(torch.zeros(vocabulary, rank)); self.B = nn.Parameter(torch.randn(rank, 50) * 0.1)
        self.head = nn.Sequential(nn.Linear(50, 32), nn.ReLU(), nn.Linear(32, 1)) # always new, always trained
    def forward(self, ids, mask):
        vectors = self.embedding(ids)
        if self.mode == "lora": vectors = vectors + self.A[ids] @ self.B
        return self.head((vectors * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)).squeeze(1)
for mode in ("scratch", "probe", "finetune", "lora"):
    net = SpamNet(mode)
    print(f"{mode:9s} trainable weights {sum(p.numel() for p in net.parameters() if p.requires_grad):7,} of {sum(p.numel() for p in net.parameters()):,}")

# %% tune | Tune the adaptation on validation data
#: Two settings decide most of the result: the learning rate of the pretrained vectors in full fine-tuning, and the rank of the LoRA update. Both are chosen on validation messages. The test set is used once, in the next cell.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def fit(net, X, mask, y, steps, lr=0.003, lr_embedding=0.001, seed=0):
    groups = [{"params": [p for name, p in net.named_parameters() if p.requires_grad and name != "embedding.weight"], "lr": lr}]
    if net.embedding.weight.requires_grad: groups.append({"params": [net.embedding.weight], "lr": lr_embedding if net.mode == "finetune" else lr})
    optimizer, order, loss_fn, done = torch.optim.AdamW(groups, weight_decay=0.0), torch.Generator().manual_seed(seed), nn.BCEWithLogitsLoss(), 0
    while done < steps:
        for batch in torch.randperm(len(y), generator=order).split(32):
            optimizer.zero_grad(); loss_fn(net(X[batch], mask[batch]), y[batch]).backward(); optimizer.step(); done += 1
            if done == steps: break
    return net.eval()
def experiment(n, seed, on, modes=("scratch", "probe", "finetune", "lora"), lr_embedding=0.001, rank=4):
    """draw n labelled messages, train the chosen variants on them, return their average precision on the validation or test messages"""
    labelled = train_pool.groupby("spam", group_keys=False).sample(frac=n / len(train_pool), random_state=seed) if n < len(train_pool) else train_pool
    frame = validation if on == "validation" else test
    X, mask = encode(labelled["text"].tolist()); y = torch.tensor(labelled["spam"].values, dtype=torch.float32)
    classical = make_pipeline(TfidfVectorizer(token_pattern=r"[a-z]+|\d+|[£$!?]"), LogisticRegression(C=10, max_iter=2000)).fit(labelled["text"], labelled["spam"])
    out = {"labelled": n, "TF-IDF + logistic regression": average_precision_score(frame["spam"], classical.predict_proba(frame["text"])[:, 1])}
    for mode in modes:
        torch.manual_seed(seed)
        net = fit(SpamNet(mode, rank), X, mask, y, steps=int(min(1500, max(300, n))), lr_embedding=lr_embedding, seed=seed)
        with torch.no_grad(): out[mode] = average_precision_score(frame["spam"], net(*encoded[on]).numpy())
    return out
mean_ap = lambda mode, **options: np.mean([experiment(200, seed, "validation", modes=(mode,), **options)[mode] for seed in range(5)])
print("200 labelled messages, average precision on the validation messages, mean of five draws")
rate_sweep = {rate: mean_ap("finetune", lr_embedding=rate) for rate in (0.0001, 0.001, 0.01, 0.1)}
for rate, ap in rate_sweep.items(): print(f"  full fine-tuning, learning rate of the pretrained vectors {rate:<6g} {ap:.3f}")
rank_sweep = {rank: mean_ap("lora", rank=rank) for rank in (1, 2, 4, 8, 16)}
for rank, ap in rank_sweep.items(): print(f"  LoRA rank {rank:2d}, {rank * (len(pretrained) + 50):7,} adapter weights                         {ap:.3f}")
best_rate = max(rate_sweep, key=rate_sweep.get)
best_rank = min(rank for rank, ap in rank_sweep.items() if ap >= max(rank_sweep.values()) - 0.005)       # the smallest rank close to the best
print(f"chosen: learning rate {best_rate}, rank {best_rank}")

# %% curve | How much labelled data does each strategy need?
sizes = (50, 100, 200, 500, 1000, len(train_pool))
curve = pd.DataFrame([experiment(n, seed, "test", lr_embedding=best_rate, rank=best_rank) for n in sizes for seed in range(5 if n < len(train_pool) else 1)])
print("average precision on the test messages (mean of five draws; one run for the full pool)")
print(curve.groupby("labelled").mean().round(3).to_string())

# %% metrics | Reference metrics for text, written out
from collections import Counter
words = lambda text: re.findall(r"[^\W_]+", text.lower())            # words and numbers, lower case
def token_f1(candidate, reference):
    c, r = words(candidate), words(reference); overlap = sum((Counter(c) & Counter(r)).values())
    return 0.0 if overlap == 0 else 2 * overlap / (len(c) + len(r))
def rouge_l(candidate, reference):
    c, r = words(candidate), words(reference)
    lcs = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]                       # longest common subsequence by dynamic programming
    for i, a in enumerate(c):
        for j, b in enumerate(r): lcs[i + 1][j + 1] = lcs[i][j] + 1 if a == b else max(lcs[i][j + 1], lcs[i + 1][j])
    longest = lcs[-1][-1]
    return 0.0 if longest == 0 else 2 * longest / (len(c) + len(r))
def bleu(candidate, reference, max_n=4):
    c, r = words(candidate), words(reference); log_precision = 0.0
    if not c or not r: return 0.0
    for n in range(1, max_n + 1):
        grams = lambda t: Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
        matched, total = sum((grams(c) & grams(r)).values()), max(len(c) - n + 1, 0)
        log_precision += np.log((matched + 1) / (total + 1)) / max_n          # add-one smoothing, needed for single sentences
    return float(min(1.0, np.exp(1 - len(r) / max(len(c), 1))) * np.exp(log_precision))
reference = "The medicine should be taken twice a day after meals."
for candidate in ("The medicine should be taken twice a day after meals.", "Take the drug two times daily, following food.",
                  "The medicine should not be taken twice a day after meals.", "The medicine should be taken twice a week after meals."):
    print(f"token F1 {token_f1(candidate, reference):.2f}   ROUGE-L {rouge_l(candidate, reference):.2f}   BLEU {bleu(candidate, reference):.2f}   {candidate}")

# %% sts | Do the metrics agree with people?
#: The sentence pairs are not stored in the repository. Create `data/sts.csv` once with `python tools/fetch_sts.py` (run in the folder above `notebooks`), then run this cell. The output below is from a real run.
from scipy.stats import spearmanr
# data/sts.csv is created once by: python tools/fetch_sts.py
sts = pd.read_csv("data/sts.csv").query("split == 'test'")           # 1,379 sentence pairs, each rated 0 to 5 by several people
pairs = list(zip(sts["sentence1"], sts["sentence2"]))
scores = {"BLEU": [bleu(b, a) for a, b in pairs], "ROUGE-L": [rouge_l(b, a) for a, b in pairs], "token F1": [token_f1(b, a) for a, b in pairs]}      # sentence 1 as the reference
tfidf = TfidfVectorizer().fit(sts["sentence1"].tolist() + sts["sentence2"].tolist())
scores["TF-IDF cosine"] = np.asarray(tfidf.transform(sts["sentence1"]).multiply(tfidf.transform(sts["sentence2"])).sum(axis=1)).ravel()
vectors = np.load("data/glove50_sts.npz"); lookup = {word: vector.astype(float) for word, vector in zip(vectors["words"], vectors["vectors"])}
mean_vector = lambda text: np.mean([lookup[w] for w in words(text) if w in lookup] or [np.zeros(50)], axis=0)
cosine = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
scores["pretrained word vectors, cosine"] = [cosine(mean_vector(a), mean_vector(b)) for a, b in pairs]
print("rank correlation with the human rating (1 would be perfect agreement)")
for name, values in scores.items(): print(f"  {name:32s} {spearmanr(values, sts['human_score'])[0]:.3f}")

# %% nb1 | Plots: the label curve and metric against human rating
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
curve.groupby("labelled").mean().plot(ax=axes[0], logx=True, marker="o")
axes[0].set(xlabel="labelled messages", ylabel="average precision on the test set", title="Adapting pretrained word vectors to spam detection")
axes[1].scatter(sts["human_score"], scores["token F1"], s=6, alpha=0.4)
axes[1].set(xlabel="human similarity rating", ylabel="token F1", title="1,379 sentence pairs")
plt.show()
