"""Every public agent_common callable must document usage and misuse."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import unittest
from pathlib import Path

import agent_common
from agent_common import model_runtime

# Discover every module in the package so a newly exported helper cannot evade
# the documentation contract.
MODULES = tuple(
    importlib.import_module(f"agent_common.{module.name}")
    for module in pkgutil.iter_modules(agent_common.__path__)
    if not module.name.startswith("_")
)


def public_functions(module):
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            yield name, obj
        elif inspect.isclass(obj) and obj.__module__ == module.__name__:
            for method_name, method in vars(obj).items():
                if method_name.startswith("_"):
                    continue
                if isinstance(method, property):
                    if method.fget is not None:
                        yield f"{name}.{method_name}", method.fget
                elif isinstance(method, classmethod):
                    yield f"{name}.{method_name}", method.__func__
                elif inspect.isfunction(method):
                    yield f"{name}.{method_name}", method


class PublicApiDocumentationTests(unittest.TestCase):
    def test_every_public_function_has_examples_and_counterexamples(self):
        missing = []
        for module in MODULES:
            for name, function in public_functions(module):
                doc = inspect.getdoc(function) or ""
                if "Example" not in doc or "Counterexample" not in doc:
                    missing.append(f"{module.__name__}.{name}")
                if len(doc) < 120:
                    missing.append(f"{module.__name__}.{name} (too short)")
        self.assertEqual(missing, [], "undocumented public API: %r" % missing)

    def test_every_public_class_has_a_docstring(self):
        missing = []
        for module in MODULES:
            for name, obj in inspect.getmembers(module):
                if (
                    not name.startswith("_")
                    and inspect.isclass(obj)
                    and obj.__module__ == module.__name__
                    and not (inspect.getdoc(obj) or "").strip()
                ):
                    missing.append(f"{module.__name__}.{name}")
        self.assertEqual(missing, [], "undocumented public classes: %r" % missing)

    def test_every_public_module_is_named_in_api_md(self):
        """A new public module must not be undiscoverable in the API index."""
        text = ((Path(__file__).resolve().parents[1] / "API.md")).read_text(encoding="utf-8")
        missing = [
            module.__name__.rsplit(".", 1)[-1]
            for module in MODULES
            if module.__name__.rsplit(".", 1)[-1] not in text
        ]
        self.assertEqual(missing, [], "modules missing from API.md: %r" % missing)

    def test_every_public_function_and_class_is_in_the_api_symbol_index(self):
        """The supported-surface document must list every public symbol."""
        text = ((Path(__file__).resolve().parents[1] / "API.md")).read_text(
            encoding="utf-8"
        )
        missing = []
        for module in MODULES:
            module_name = module.__name__.rsplit(".", 1)[-1]
            for name, obj in inspect.getmembers(module):
                if name.startswith("_"):
                    continue
                if not (
                    inspect.isfunction(obj) or inspect.isclass(obj)
                ):
                    continue
                if getattr(obj, "__module__", None) != module.__name__:
                    continue
                qualified = "%s.%s" % (module_name, name)
                if qualified not in text:
                    missing.append(qualified)
        self.assertEqual(
            missing, [], "public symbols missing from API.md: %r" % missing
        )


    def test_the_readme_default_level_table_matches_the_catalog(self):
        """The documented defaults are the catalog's, not a hand-copied table.

        The table duplicated the catalog and had drifted (it still claimed
        ``medium`` for qwen after the catalog said ``none``); a table in prose
        cannot be verified by reading it, so it is verified against the data.
        """
        import json

        readme = ((Path(__file__).resolve().parents[1] / "README.md")).read_text(encoding="utf-8")
        catalog = json.loads(
            ((Path(__file__).resolve().parents[1] / "agent_common") / "model_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        levels = {
            entry["id"]: entry["default_reasoning_level"]
            for entry in catalog["models"]
            if entry.get("default_reasoning_level")
        }
        documented = {}
        for line in readme.splitlines():
            if not line.startswith("| `"):
                continue
            cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
            if len(cells) >= 2 and cells[1] and not cells[1].startswith("the model"):
                documented[cells[0]] = cells[1]
        for model, level in levels.items():
            self.assertIn(model, documented, "README table omits %s" % model)
            self.assertEqual(
                documented[model],
                level,
                "README says %s=%s, catalog says %s" % (model, documented[model], level),
            )


    def test_the_readme_inventory_names_every_public_module(self):
        """The file inventory is documentation, so it drifts like documentation.

        README.md lists what the package contains; a module added by a split
        (``endpoint``, ``catalog``, ``errors``) was missing from it while the
        API index was updated, and nothing failed.  Both lists are now checked.
        """
        readme = ((Path(__file__).resolve().parents[1] / "README.md")).read_text(encoding="utf-8")
        # The inventory is the fenced block after the "It owns the files" line:
        # `agent_common/` also appears INSIDE the block, so searching for it
        # first lands on the closing fence.
        start = readme.index("```", readme.index("It owns the files"))
        block = readme[start:readme.index("```", start + 3)]
        # Require the file name, not a bare module name: `proxy` inside the
        # llm_retry description satisfied the old substring check while proxy.py
        # was absent from the inventory.
        missing = [
            f"{module.__name__.rsplit('.', 1)[-1]}.py"
            for module in MODULES
            if f"{module.__name__.rsplit('.', 1)[-1]}.py" not in block
        ]
        self.assertEqual(missing, [], "README inventory omits: %r" % missing)

    def test_api_md_catalog_example_uses_no_private_runtime_name(self):
        """The compatibility section excludes ``_name``; the recipe must obey it."""
        text = ((Path(__file__).resolve().parents[1] / "API.md")).read_text(encoding="utf-8")
        self.assertNotIn("_MODEL_CATALOG_PATH", text)
        # The example also needs the module it calls; a snippet that imports only
        # ``catalog`` would raise NameError on ``model_runtime``.
        self.assertIn("from agent_common import catalog, model_runtime", text)

    def test_api_md_typical_flow_records_the_selection_with_to_record(self):
        # ``effective_agent_model`` takes an argv sequence, not an
        # AgentSelection; the documented flow must not raise TypeError.
        text = ((Path(__file__).resolve().parents[1] / "API.md")).read_text(encoding="utf-8")
        self.assertNotIn("effective_agent_model(selection)", text)
        self.assertIn("selection.to_record()", text)
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="dots3-note-preview"
        )
        self.assertIn("llm-pi-ai", model_runtime.dsh_patch_text(selection))
        self.assertIsInstance(model_runtime.selection_env(selection), dict)
        self.assertEqual(selection.to_record()["model"], "dots3-note-preview")


if __name__ == "__main__":
    unittest.main()
