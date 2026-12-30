"""CNN forward pass, ART view equivalence, checkpointing and a 1-epoch training run."""

import numpy as np
import torch

from src.models.cnn import ARTLastHiddenView, MnistCNN, count_parameters, describe_architecture, load_model, save_model
from src.models.evaluate import predict
from src.models.train import train_model

MODEL_CFG = {"in_channels": 1, "conv_channels": [32, 64], "hidden_dim": 128, "dropout": 0.25, "num_classes": 10}


def test_forward_shapes():
    m = MnistCNN.from_config(MODEL_CFG).eval()
    x = torch.randn(4, 1, 28, 28)
    assert m(x).shape == (4, 10)
    assert m.forward_features(x).shape == (4, 128)
    assert (m.forward_features(x) >= 0).all()                 # post-ReLU activations
    assert count_parameters(m) == 421642
    rows = describe_architecture(m)
    assert rows[-1]["output_shape"] == [10]


def test_art_view_matches_model_and_orders_layers():
    torch.manual_seed(0)
    m = MnistCNN.from_config(MODEL_CFG).eval()
    v = ARTLastHiddenView(m).eval()
    x = torch.randn(3, 1, 28, 28)
    assert torch.allclose(m(x), v(x))
    assert list(v._modules)[-1] == "hidden"                  # ART analyses the last child


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(1)
    m = MnistCNN.from_config(MODEL_CFG).eval()
    path = save_model(m, tmp_path / "m.pt", MODEL_CFG, {"cache_key": "abc"})
    m2 = load_model(path)
    x = torch.randn(2, 1, 28, 28)
    assert torch.allclose(m(x), m2(x))
    assert not m2.training


def test_train_one_epoch_and_determinism(toy_data, tiny_cfg):
    x, y = toy_data
    m1, h1 = train_model(x[:160], y[:160], x[160:], y[160:], tiny_cfg, torch.device("cpu"))
    m2, h2 = train_model(x[:160], y[:160], x[160:], y[160:], tiny_cfg, torch.device("cpu"))
    assert len(h1["train_loss"]) == tiny_cfg["training"]["epochs"]
    assert np.isfinite(h1["train_loss"]).all()
    assert np.allclose(h1["train_loss"], h2["train_loss"])   # same seed -> same training
    p1, prob = predict(m1, x[:10])
    p2, _ = predict(m2, x[:10])
    assert np.array_equal(p1, p2) and prob.shape == (10, 10)
    assert np.allclose(prob.sum(1), 1, atol=1e-5)
