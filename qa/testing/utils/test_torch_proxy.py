from unittest.mock import MagicMock, patch

import pytest

import ai.tools.utilities.torch_proxy as torch_proxy_mod
from ai.tools.utilities.torch_proxy import _load_torch, _TorchAttrProxy, _TorchLoader, _TorchModuleProxy


@pytest.fixture(autouse=True)
def _reset_torch_loader():
    _TorchLoader.module = None
    _TorchLoader.import_error = None
    yield
    _TorchLoader.module = None
    _TorchLoader.import_error = None


def test_load_torch_success():
    with patch("ai.tools.utilities.torch_proxy.import_module") as mock_import:
        mock_import.return_value = "mocked_torch"
        module = _load_torch()
        assert module == "mocked_torch"
        assert _TorchLoader.module == "mocked_torch"

        mock_import.reset_mock()
        module2 = _load_torch()
        assert module2 == "mocked_torch"
        mock_import.assert_not_called()


def test_load_torch_import_error():
    with patch("ai.tools.utilities.torch_proxy.import_module") as mock_import:
        mock_import.side_effect = ImportError("No module named 'torch'")

        with pytest.raises(RuntimeError, match="torch is unavailable in this environment"):
            _load_torch()

        assert _TorchLoader.import_error is not None

        mock_import.reset_mock()
        with pytest.raises(RuntimeError, match="torch is unavailable"):
            _load_torch()
        mock_import.assert_not_called()


def test_torch_module_proxy_getattr():
    mock_torch = MagicMock()
    mock_torch.tensor = "tensor_func"

    with patch("ai.tools.utilities.torch_proxy.import_module", return_value=mock_torch):
        proxy = _TorchModuleProxy()
        assert proxy.tensor == "tensor_func"


def test_torch_module_proxy_dir():
    mock_torch = MagicMock()
    mock_torch.__dir__ = MagicMock(return_value=["tensor", "nn"])

    with patch("ai.tools.utilities.torch_proxy.import_module", return_value=mock_torch):
        proxy = _TorchModuleProxy()
        assert set(dir(proxy)).issuperset({"tensor", "nn"})


def test_torch_module_proxy_dir_error():
    with patch("ai.tools.utilities.torch_proxy.import_module", side_effect=ImportError):
        proxy = _TorchModuleProxy()
        assert dir(proxy) == []


def test_torch_attr_proxy():
    mock_torch = MagicMock()
    mock_nn = MagicMock()
    mock_nn.Linear = "LinearLayer"
    mock_torch.nn = mock_nn

    with patch("ai.tools.utilities.torch_proxy.import_module", return_value=mock_torch):
        proxy = _TorchAttrProxy("nn")

        assert proxy.Linear == "LinearLayer"

        mock_nn.return_value = "called_nn"
        assert proxy(1, 2, kw="arg") == "called_nn"
        mock_nn.assert_called_once_with(1, 2, kw="arg")
