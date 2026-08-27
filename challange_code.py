"""
CodeToAGI — Deep Learning Series
Episode 11 Challenge Solution
Train with MSE, MAE, Huber (regression) + BCEWithLogits (binary classification)
and compare loss curves.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------
# 1. Synthetic Data
# -------------------------------------------------
def get_regression_data(n_samples=2000, noise=15.0, random_state=42):
    X, y = make_regression(
        n_samples=n_samples,
        n_features=1,
        noise=noise,
        random_state=random_state
    )
    # Add some outliers to make the difference between losses visible
    outlier_idx = np.random.choice(n_samples, size=40, replace=False)
    y[outlier_idx] += np.random.normal(0, 80, size=40)

    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return (
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
    )


def get_classification_data(n_samples=2000, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=1.2,
        random_state=random_state,
    )
    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return (
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
    )


# -------------------------------------------------
# 2. Simple MLP
# -------------------------------------------------
class SimpleMLP(nn.Module):
    def __init__(self, in_features, out_features=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, out_features),
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------
# 3. Training helper
# -------------------------------------------------
def train_model(
    model,
    criterion,
    X_train,
    y_train,
    epochs=150,
    lr=0.01,
    batch_size=64,
):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)

        avg_loss = epoch_loss / len(dataset)
        history.append(avg_loss)

        if (epoch + 1) % 30 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.5f}")

    return history


# -------------------------------------------------
# 4. Main Challenge
# -------------------------------------------------
def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 60)
    print("EP11 Challenge — Loss Functions Comparison")
    print("=" * 60)

    # ---------- Regression ----------
    print("\n[1/2] Regression task (MSE vs MAE vs Huber)")
    X_reg, y_reg, _, _ = get_regression_data()

    losses_reg = {}
    criteria = {
        "MSE": nn.MSELoss(),
        "MAE": nn.L1Loss(),
        "Huber": nn.HuberLoss(delta=1.0),
    }

    for name, criterion in criteria.items():
        print(f"\nTraining with {name}...")
        model = SimpleMLP(in_features=1, out_features=1)
        history = train_model(model, criterion, X_reg, y_reg, epochs=120, lr=0.02)
        losses_reg[name] = history

    # ---------- Binary Classification ----------
    print("\n[2/2] Binary classification (BCEWithLogitsLoss)")
    X_clf, y_clf, _, _ = get_classification_data()

    print("\nTraining with BCEWithLogitsLoss...")
    model_clf = SimpleMLP(in_features=2, out_features=1)
    bce_criterion = nn.BCEWithLogitsLoss()
    losses_clf = train_model(
        model_clf, bce_criterion, X_clf, y_clf, epochs=120, lr=0.02
    )

    # ---------- Plot ----------
    plt.figure(figsize=(12, 5))

    # Regression losses
    plt.subplot(1, 2, 1)
    for name, hist in losses_reg.items():
        plt.plot(hist, label=name, linewidth=2)
    plt.title("Regression Losses", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale("log")

    # Classification loss
    plt.subplot(1, 2, 2)
    plt.plot(losses_clf, label="BCEWithLogits", color="#ff79c6", linewidth=2)
    plt.title("Binary Classification (BCEWithLogits)", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("ep11_loss_curves.png", dpi=150, bbox_inches="tight")
    print("\n✓ Plot saved → ep11_loss_curves.png")
    plt.show()

    # Quick conclusion
    print("\n" + "=" * 60)
    print("Which converged fastest?")
    print("→ Look at the curves. Usually Huber & MSE drop fastest early on.")
    print("→ MAE is more robust but often slower near the minimum.")
    print("→ BCEWithLogits converges very cleanly on well-separated data.")
    print("=" * 60)


if __name__ == "__main__":
    main()
