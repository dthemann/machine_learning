# %% setup | Imports, data and a reproducible setup
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0); torch.set_num_threads(1)            # same numbers on every run
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data / 16, digits.target, test_size=0.25, stratify=digits.target, random_state=0)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=0)
as_tensors = lambda X, y: (torch.tensor(X, dtype=torch.float32), torch.tensor(y))
(Xf, yf), (Xv, yv), (Xt, yt) = as_tensors(X_fit, y_fit), as_tensors(X_val, y_val), as_tensors(X_test, y_test)
print(f"fit on {len(Xf)} images, validate on {len(Xv)}, test on {len(Xt)}; inputs scaled to 0..1")

# %% model | A network is a stack of layers
def mlp(hidden=(32,), dropout=0.0):
    layers, width = [], 64
    for units in hidden:
        layers += [nn.Linear(width, units), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else [])
        width = units
    return nn.Sequential(*layers, nn.Linear(width, 10))    # the last layer outputs one score (logit) per digit
net = mlp()
print(net)
print("trainable parameters:", sum(p.numel() for p in net.parameters()), "= 64*32 + 32 + 32*10 + 10")
loss_fn = nn.CrossEntropyLoss()                            # softmax + negative log-likelihood in one step
print(f"loss before training: {loss_fn(net(Xf), yf).item():.3f}   (guessing among 10 classes costs ln 10 = {np.log(10):.3f})")

# %% train | The training loop
def train(net, epochs=30, lr=0.003, optimizer="adam", weight_decay=0.0, batch_size=32, data=(Xf, yf), seed=0, log=None):
    make = {"sgd": lambda p: torch.optim.SGD(p, lr=lr, weight_decay=weight_decay),
            "momentum": lambda p: torch.optim.SGD(p, lr=lr, momentum=0.9, weight_decay=weight_decay),
            "adam": lambda p: torch.optim.AdamW(p, lr=lr, weight_decay=weight_decay)}[optimizer]
    opt, order, history = make(net.parameters()), torch.Generator().manual_seed(seed), []
    X, y = data
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(X), generator=order).split(batch_size):
            opt.zero_grad()                                # 1. forget the old gradients
            loss = loss_fn(net(X[batch]), y[batch])        # 2. forward pass and loss on one mini-batch
            loss.backward()                                # 3. backpropagation: gradient of the loss for every weight
            opt.step()                                     # 4. move the weights a small step against the gradient
        net.eval()
        with torch.no_grad():
            history.append((loss_fn(net(X), y).item(), loss_fn(net(Xv), yv).item(), (net(Xv).argmax(1) == yv).float().mean().item()))
        if log and epoch % log == 0:
            print(f"epoch {epoch:3d}   training loss {history[-1][0]:.3f}   validation loss {history[-1][1]:.3f}   validation accuracy {history[-1][2]:.3f}")
    return np.array(history)
accuracy = lambda net, X, y: (net(X).argmax(1) == y).float().mean().item()
torch.manual_seed(0); net = mlp()
history = train(net, log=5)
print(f"test accuracy: {accuracy(net, Xt, yt):.3f}")

# %% lr | The learning rate decides everything else
rates, sweep = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0), {}
for optimizer in ("sgd", "momentum", "adam"):
    for lr in rates:
        torch.manual_seed(0)
        sweep[optimizer, lr] = train(mlp(), lr=lr, optimizer=optimizer)[-1, 1]
print("validation loss after 30 epochs (2.30 is the level of guessing)")
print("learning rate      SGD  momentum      Adam")
for lr in rates:
    print(f"{lr:13g} " + "".join(f"{sweep[optimizer, lr]:10.3f}" for optimizer in ("sgd", "momentum", "adam")))

# %% reg | Overfitting, and three ways to contain it
#: A wide network trained for 300 epochs. Early stopping keeps the epoch with the lowest validation loss.
def long_run(label, **options):
    torch.manual_seed(0)
    net = mlp(hidden=(256, 256), dropout=options.pop("dropout", 0.0))
    h = train(net, epochs=300, lr=0.001, **options)
    best = h[:, 1].argmin()
    print(f"{label:28s} final: training loss {h[-1, 0]:.4f}  validation loss {h[-1, 1]:.3f}   best epoch {best + 1:3d} with validation loss {h[best, 1]:.3f}   test accuracy at the end {accuracy(net.eval(), Xt, yt):.3f}")
    return h
curves = {"no regularisation": long_run("no regularisation"),
          "weight decay 0.1": long_run("weight decay 0.1", weight_decay=0.1),
          "dropout 0.5": long_run("dropout 0.5", dropout=0.5)}

# %% compare | Is a network the right tool here?
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
scores = {}
for name, model in (("logistic regression", LogisticRegression(max_iter=2000)), ("gradient boosting", HistGradientBoostingClassifier(random_state=0)), ("support vector machine, RBF kernel", SVC(C=10, gamma="scale"))):
    scores[name] = model.fit(X_train, y_train).score(X_test, y_test)
full = as_tensors(X_train, y_train)                        # the networks now train on all 1,347 training images
torch.manual_seed(0); wide = mlp(hidden=(256, 256), dropout=0.5); train(wide, epochs=60, lr=0.001, weight_decay=0.1, data=full)
scores["network 64-256-256-10, regularised"] = accuracy(wide.eval(), Xt, yt)
cnn = nn.Sequential(nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 16, 10))
torch.manual_seed(0)
for layer in cnn:
    if hasattr(layer, "reset_parameters"): layer.reset_parameters()
train(cnn, epochs=40, lr=0.002, weight_decay=0.05, data=full)
scores["small convolutional network"] = accuracy(cnn.eval(), Xt, yt)
for name, score in scores.items():
    print(f"{name:36s} test accuracy {score:.3f}   errors on 450 images: {round((1 - score) * 450):2d}")

# %% nb1 | Plots: loss curves and the weights of the hidden units
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(history[:, 0], label="training"); axes[0].plot(history[:, 1], label="validation")
axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="64-32-10 network, Adam"); axes[0].legend()
for label, h in curves.items(): axes[1].plot(h[:, 1], label=label)
axes[1].set(xlabel="epoch", ylabel="validation loss", yscale="log", title="64-256-256-10 network, 300 epochs"); axes[1].legend()
plt.show()
weights = net[0].weight.detach().numpy()
fig, axes = plt.subplots(4, 8, figsize=(10, 5))
for ax, w in zip(axes.ravel(), weights):
    ax.imshow(w.reshape(8, 8), cmap="RdBu_r", vmin=-abs(w).max(), vmax=abs(w).max()); ax.axis("off")
plt.suptitle("Input weights of the 32 hidden units"); plt.show()
