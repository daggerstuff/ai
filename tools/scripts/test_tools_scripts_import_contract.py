"""Import/contract tests for ``tools/scripts/`` dataset processors.

These modules used to resolve their prompt-generator siblings through
``sys.path.append()`` calls pointing at a hardcoded ``/root/pixelated/ai/...``
layout that does not exist on this machine, plus bare ``from prompt_generator
import ...`` statements that raised ``ModuleNotFoundError`` at import time.  The
repair switched them to the namespaced package paths that actually exist
(``prompts.agents.prompt_generator``) and dropped the path hacks, matching the
``ai.tools.scripts.lora_format_converter`` precedent already in the same files.

These tests only exercise module import and name binding.  They deliberately do
NOT instantiate the processor classes: the constructors read absolute
``/root/pixelated/...`` data directories that are unreadable here, so
construction would fail for reasons unrelated to the import contract.  The
remaining ``/root/pixelated`` data-path literals inside function bodies are
tracked separately and are out of scope for this test.
"""

import importlib
from pathlib import Path

import pytest

# The four repaired dataset processors, addressed by their real package paths.
CALLER_MODULES = [
    "ai.tools.scripts.process_all_datasets",
    "ai.tools.scripts.process_raw_datasets",
    "ai.tools.scripts.process_v2_data",
    "ai.tools.scripts.rebuild_contextual_dataset",
]

# Names each caller must have bound after the repair.  Keyed by module so a
# regression that drops one binding is reported per module rather than as one
# opaque failure.
EXPECTED_BINDINGS = {
    "ai.tools.scripts.process_all_datasets": ("TherapeuticPromptGenerator", "LoRAFormatConverter"),
    "ai.tools.scripts.process_raw_datasets": ("TherapeuticPromptGenerator",),
    "ai.tools.scripts.process_v2_data": ("TherapeuticPromptGenerator",),
    "ai.tools.scripts.rebuild_contextual_dataset": (
        "ContextualPromptGenerator",
        "LoRAFormatConverter",
    ),
}

# ``tools/scripts/test_tools_scripts_import_contract.py``.  The ``ai.`` prefix in
# the module names below is the repository directory itself (``.`` and ``..`` on
# ``pythonpath`` per pytest.ini), so the source paths are read from each imported
# module's own ``__file__`` rather than reconstructed from the dotted name.
TEST_FILE = Path(__file__).resolve()


@pytest.fixture(scope="module")
def imported_callers():
    """Import each caller module once and hand the module objects to the tests.

    Importing here (rather than inside each test) keeps a broken import from
    being masked: a bare ``from x import y`` at module scope fails during the
    import itself, which is the condition these tests exist to catch.
    """
    return {name: importlib.import_module(name) for name in CALLER_MODULES}


@pytest.mark.parametrize("module_name", CALLER_MODULES)
def test_caller_module_imports(imported_callers, module_name):
    """Each repaired caller imports cleanly via its package path."""
    module = imported_callers[module_name]
    assert module is not None
    assert module.__name__ == module_name


@pytest.mark.parametrize("module_name", CALLER_MODULES)
def test_caller_binds_required_names(imported_callers, module_name):
    """Each caller has the generator/converter names it uses, actually bound."""
    module = imported_callers[module_name]
    for attr in EXPECTED_BINDINGS[module_name]:
        assert getattr(module, attr, None) is not None, f"{module_name} is missing {attr}"


@pytest.mark.parametrize(
    ("module_name", "expected_name"),
    [
        ("ai.tools.scripts.process_all_datasets", "TherapeuticPromptGenerator"),
        ("ai.tools.scripts.process_raw_datasets", "TherapeuticPromptGenerator"),
        ("ai.tools.scripts.process_v2_data", "TherapeuticPromptGenerator"),
        ("ai.tools.scripts.rebuild_contextual_dataset", "ContextualPromptGenerator"),
    ],
)
def test_generators_resolve_to_prompts_agents(module_name, expected_name):
    """The bound generator classes come from ``prompts.agents``, not a sibling hack.

    Asserting on the defining module (not just that the attribute exists) is what
    makes this a contract test: a module that re-exports or aliases the name from
    somewhere else would still fail here.
    """
    module = importlib.import_module(module_name)
    cls = getattr(module, expected_name)
    assert cls.__module__.startswith("prompts.agents."), (
        f"{expected_name} in {module_name} resolved to {cls.__module__}, expected a prompts.agents module"
    )


@pytest.mark.parametrize("module_name", CALLER_MODULES)
def test_no_sys_path_append_of_hardcoded_root(module_name):
    """No caller still appends the unreadable ``/root/pixelated`` root to ``sys.path``.

    Those path literals were inert (``/root/pixelated/ai`` is not readable by this
    user) but they documented an intent to rely on a layout that does not exist,
    and the bare sibling imports they enabled are the bug this suite guards.  Only
    the ``sys.path.append`` lines are asserted on: the ``/root/pixelated`` data
    paths inside function bodies are separate, tracked work.
    """
    module = importlib.import_module(module_name)
    source_path = Path(module.__file__)
    assert source_path.is_file(), f"could not resolve source for {module_name}"
    assert source_path.resolve().parent == TEST_FILE.parent, (
        f"{module_name} resolved to {source_path}, expected it beside {TEST_FILE.name}"
    )
    source = source_path.read_text(encoding="utf-8")
    offenders = [line for line in source.splitlines() if "sys.path.append" in line and "/root/pixelated" in line]
    assert not offenders, f"{module_name} still hardcodes /root/pixelated in sys.path.append: {offenders}"
