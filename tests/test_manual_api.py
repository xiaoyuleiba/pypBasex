"""Keep translated numerical references aligned with the live English API."""

import inspect
import re
from importlib import import_module
from pathlib import Path

import pytest

MANUAL = Path("docs/manual")


def numerical_api():
    """Follow the public members listed by the English autodoc directives."""
    source = (MANUAL / "_shared/api-modules.rst").read_text(encoding="utf-8")
    for module_name in re.findall(r"^\.\. automodule:: (\S+)", source, re.M):
        module = import_module(module_name)
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != module_name:
                continue
            if inspect.isclass(obj) or inspect.isfunction(obj):
                yield f"{module_name}.{name}", obj
            if inspect.isclass(obj):
                for method in vars(obj):
                    if not method.startswith("_") and inspect.isroutine(
                        member := getattr(obj, method)
                    ):
                        yield f"{module_name}.{name}.{method}", member
    for name in re.findall(r"^\.\. autofunction:: (\S+)", source, re.M):
        module_name, function = name.rsplit(".", 1)
        yield name, getattr(import_module(module_name), function)


@pytest.mark.parametrize("language", ["zh", "ja"])
def test_numerical_api_translation(language):
    source = (MANUAL / language / "api-modules.rst").read_text(encoding="utf-8")
    api = dict(numerical_api())
    sections = re.split(
        r"^\.\. auto(?:class|function|method):: (\S+)\n", source, flags=re.M
    )
    names, descriptions = sections[1::2], sections[2::2]
    assert sorted(names) == sorted(api)
    for name, body in zip(names, descriptions, strict=True):
        signature = inspect.signature(api[name])
        expected = set(signature.parameters) - {"self", "cls"}
        fields = re.findall(r"^   :(?:param|ivar) (\w+): (.+)$", body, re.M)
        assert sorted(key for key, _ in fields) == sorted(expected), name
        for text in [body.strip().splitlines()[0], *(value for _, value in fields)]:
            assert re.search(r"[ぁ-ヿ一-鿿]", text), (language, name, text)
