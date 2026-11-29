import pytest

from vibra.models import train


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    """Small but complete set of trained and exported models, shared by the tests."""
    out = tmp_path_factory.mktemp("models")
    train.main(["--out", str(out), "--n-per-class", "90", "--n-ref-per-load", "120"])
    return out
