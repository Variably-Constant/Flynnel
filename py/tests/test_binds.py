"""Every exported name, and what it binds.

The census reads ``__binds__`` to prove the package covers the crate, so
these hold the table to what the package actually exports: no name the
table lacks, no entry for a name that is not there, every name reachable
both as an attribute and through its submodule's import, and every path in
the census's form. The last test fails on any member of an exported class
that no test in this suite reaches.
"""

import builtins
import importlib
import os
import re
import types

import flynnel


def exported(module=flynnel._flynnel, prefix=""):
    """Every public name under ``module``, dotted, descending into its
    submodules."""
    names = []
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if isinstance(value, types.ModuleType):
            names.extend(exported(value, f"{prefix}{name}."))
        else:
            names.append(prefix + name)
    return sorted(names)


def resolve(root, dotted):
    value = root
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def test_every_exported_name_is_in_the_table_and_nothing_else_is():
    assert exported() == sorted(flynnel.__binds__)


def test_each_name_resolves_from_the_package_and_imports_by_its_module():
    for name in flynnel.__binds__:
        assert resolve(flynnel, name) is resolve(flynnel._flynnel, name), name
        module, _, leaf = name.rpartition(".")
        if module:
            imported = importlib.import_module(f"flynnel.{module}")
            assert getattr(imported, leaf) is resolve(flynnel, name), name


def test_the_package_and_each_submodule_have_a_help_text():
    modules = {"flynnel"} | {
        f"flynnel.{module}"
        for name in flynnel.__binds__
        for module in [name.rpartition(".")[0]]
        if module
    }
    modules |= {module.rpartition(".")[0] for module in modules if module.count(".") > 1}
    for module in sorted(modules):
        text = importlib.import_module(module).__doc__
        assert text and text.strip().endswith("."), module


def test_the_root_shadows_no_builtin():
    assert not set(flynnel.__all__) & set(dir(builtins))


def test_every_bound_path_is_written_as_the_census_writes_it():
    for name, paths in flynnel.__binds__.items():
        assert paths, name
        for path in paths:
            assert re.fullmatch(r"crate(::[A-Za-z_][A-Za-z0-9_]*)+", path), (name, path)


def test_the_version_is_the_crates():
    assert re.fullmatch(r"\d+\.\d+\.\d+", flynnel.__version__)


def members():
    """Each public member of each exported class: its methods and fields,
    leaving out an enum's variants, which are instances of the class."""
    found = []
    for name in flynnel.__binds__:
        cls = resolve(flynnel, name)
        if not isinstance(cls, type):
            continue
        for attr, value in vars(cls).items():
            if attr.startswith("_") or isinstance(value, cls):
                continue
            found.append((name, attr))
    return found


def suite_source():
    here = os.path.dirname(__file__)
    text = ""
    for entry in sorted(os.listdir(here)):
        if entry.endswith(".py"):
            with open(os.path.join(here, entry), encoding="utf-8") as handle:
                text += handle.read() + "\n"
    return text


def test_every_member_the_package_exposes_is_reached_by_the_suite():
    corpus = suite_source()
    missing = []
    for cls, attr in members():
        # Read or called as an attribute, or named as a plan option.
        as_attribute = re.search(r"\.\s*" + re.escape(attr) + r"\b", corpus)
        as_option = re.search(r"[\"']" + re.escape(attr) + r"[\"']", corpus)
        if not (as_attribute or as_option):
            missing.append(f"{cls}.{attr}")
    assert not missing, "exposed but reached by no test: " + ", ".join(sorted(missing))
