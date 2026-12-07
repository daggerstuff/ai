"""``sys.modules`` stubs required before ``pixel_inference_service`` is imported.

``test_mera_clinical_prediction`` needs ``models.pixel_base_model``, ``pixel``
and ``inference_wrapper`` replaced before the service module executes its own
imports. Importing this module installs the stubs; the test module restores
``inference_wrapper`` immediately after importing the service.
"""

import sys
import types

_PIXEL_BASE_MOD = types.ModuleType("models.pixel_base_model")
_PIXEL_BASE_MOD.PixelBaseModel = object
sys.modules["models.pixel_base_model"] = _PIXEL_BASE_MOD
sys.modules["pixel.models"] = types.ModuleType("pixel.models")
sys.modules["pixel"] = types.ModuleType("pixel")

# Mock inference_wrapper
REAL_INFERENCE_WRAPPER = sys.modules.get("inference_wrapper")
_inference_wrapper = types.ModuleType("inference_wrapper")
_inference_wrapper.DEFAULT_LATENCY_BUDGET_SECONDS = 30.0
_inference_wrapper.JsonLeakageError = Exception
_inference_wrapper.LatencyExceededError = Exception
_inference_wrapper.SelectionParseError = Exception
_inference_wrapper.PalInferenceWrapper = object
sys.modules["inference_wrapper"] = _inference_wrapper
