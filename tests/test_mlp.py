"""Testes do MLP implementado do zero."""

from __future__ import annotations

import sys
from pathlib import Path

# Permite importar os módulos de src/ sem transformar src/ em pacote.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from data import load_data  # noqa: E402
from gradient_check import check_gradients  # noqa: E402
from mlp_scratch import MLP  # noqa: E402


def test_forward_output_shapes() -> None:
    """As ativações e a saída devem ter as formas definidas pela arquitetura."""
    model = MLP([2, 4, 3, 1], seed=1)
    probability, cache = model.forward([0.5, -0.2])

    assert isinstance(probability, float)
    assert 0.0 < probability < 1.0

    activations = cache["activations"]
    pre_activations = cache["pre_activations"]

    assert [len(layer) for layer in activations] == [2, 4, 3, 1]
    assert [len(layer) for layer in pre_activations] == [4, 3, 1]


def test_xor_loss_decreases() -> None:
    """A perda final no XOR deve ser menor que a perda inicial."""
    X = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    y = [0, 1, 1, 0]

    model = MLP([2, 8, 1], seed=0, learning_rate=0.1)
    initial_loss = model.dataset_loss(X, y)
    history = model.train(X, y, epochs=1000, batch_size=4)
    final_loss = history["train_loss"][-1]

    assert final_loss < initial_loss
    assert model.predict(X) == [0, 1, 1, 0]


def test_gradient_check_passes() -> None:
    """O gradient checking deve ficar abaixo do limite definido no projeto."""
    result = check_gradients()
    assert result["max_relative_error"] < 1e-5


def test_same_seed_same_result() -> None:
    """Duas redes criadas e treinadas com a mesma seed devem ser idênticas."""
    data = load_data()
    X = data["X_train"][:12]
    y = data["y_train"][:12]

    first_model = MLP([2, 4, 1], seed=7)
    second_model = MLP([2, 4, 1], seed=7)

    first_history = first_model.train(X, y, epochs=3, batch_size=4)
    second_history = second_model.train(X, y, epochs=3, batch_size=4)

    assert first_model.weights == second_model.weights
    assert first_model.biases == second_model.biases
    assert first_history == second_history
    assert first_model.predict_proba(data["X_test"]) == second_model.predict_proba(
        data["X_test"]
    )
