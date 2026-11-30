"""Train EmbedPlan from a lookup table of embeddings, without a model download."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from embedplan import EmbedPlan, split_transitions
from embedplan.datasets import load_toy_ferry
from embedplan.encoders import HashingEncoder


def main():
    dataset = load_toy_ferry(n_problems=8, n_plans=2, random_state=0)
    # Build a reproducible table for the example. Substitute your saved vectors here.
    texts = sorted({text for pair in dataset.X for text in pair} | set(dataset.y))
    vectors = HashingEncoder(n_features=256)(texts)
    table = dict(zip(texts, vectors))

    def lookup(batch):
        return np.stack([table[text] for text in batch])

    X_train, X_test, y_train, y_test, _, _ = split_transitions(
        dataset.X, dataset.y, dataset.groups, protocol="interpolation", random_state=0
    )
    model = EmbedPlan(
        encoder=lookup, device="cpu", max_epochs=5, random_state=0
    ).fit(X_train, y_train)
    print(model.evaluate(X_test, y_test, ks=(1, 5)))

    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "embedplan.pt"
        model.save(checkpoint)
        restored = EmbedPlan.load(checkpoint, encoder=lookup, device="cpu")
        predictions = model.predict(X_test[:5])
        assert restored.predict(X_test[:5]) == predictions
        print("Predictions after reload:", predictions)


if __name__ == "__main__":
    main()
