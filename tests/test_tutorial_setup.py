"""Exercise tutorial environment selection without installing or removing packages."""

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from packaging.requirements import InvalidRequirement, Requirement

from tutorials import _support


def _profile_versions(name):
    versions = {}
    for line in (_support.ROOT / "tutorials" / name).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        requirement = Requirement(line)
        for bound in requirement.specifier:
            if bound.operator == "==":
                versions[requirement.name.lower()] = bound.version
    return versions


@pytest.fixture
def runtime(monkeypatch):
    """A fresh kernel, package inventory, and controllable hardware boundary."""
    state = SimpleNamespace(
        versions=_profile_versions("requirements.txt"),
        hardware_gpu=False,
        colab=False,
        installs=[],
        removals=[],
        environ=dict(os.environ),
        reported_platform=None,
    )
    state.environ.pop("JAX_PLATFORMS", None)

    def install(arguments):
        state.installs.append(list(arguments))
        for argument in arguments:
            try:
                requirement = Requirement(argument)
            except InvalidRequirement:
                continue
            for bound in requirement.specifier:
                if bound.operator == "==":
                    state.versions[requirement.name.lower()] = bound.version
                    if requirement.name == "jax" and "cuda12" in requirement.extras:
                        state.versions["jax-cuda12-plugin"] = bound.version
                        state.versions["jax-cuda12-pjrt"] = bound.version

    def command(arguments, **kwargs):
        # An unexpected command must not fall through to the real subprocess API.
        assert arguments[:5] == [sys.executable, "-m", "pip", "uninstall", "-y"]
        state.removals.append(arguments[5:])
        for package in arguments[5:]:
            state.versions.pop(package, None)
        return SimpleNamespace(returncode=0, stdout="")

    config = SimpleNamespace(x64_enabled=False)
    config.update = lambda name, value: setattr(config, "x64_enabled", value)
    state.synchronize = Mock()
    jax = ModuleType("jax")
    jax.__version__ = state.versions["jax"]
    jax.config = config
    jax.numpy = SimpleNamespace(
        ones=lambda _: SimpleNamespace(block_until_ready=state.synchronize)
    )

    def devices():
        selected = "gpu" if state.environ.get("JAX_PLATFORMS") == "cuda" else "cpu"
        platform = state.reported_platform or selected
        return [SimpleNamespace(platform=platform, device_kind=f"Test {platform}")]

    jax.devices = Mock(side_effect=devices)
    nuox = ModuleType("nuox")
    nuox.__file__ = str(_support.ROOT / "nuox" / "__init__.py")
    # setup's preflight sees an uninitialized kernel; imports resolve to these
    # harmless modules after package/device decisions have been made.
    state.modules = {}
    state.jax = jax
    monkeypatch.setattr(_support, "sys", SimpleNamespace(
        executable=sys.executable, version_info=(3, 12, 0), modules=state.modules
    ))
    monkeypatch.setattr(_support, "os", SimpleNamespace(environ=state.environ))
    monkeypatch.setattr(_support, "subprocess", SimpleNamespace(
        run=command, PIPE=-1, STDOUT=-2
    ))
    monkeypatch.setattr(_support, "_version", lambda name: state.versions.get(name.lower()))
    monkeypatch.setattr(_support, "_gpu_available", lambda: state.hardware_gpu)
    monkeypatch.setattr(_support, "_colab", lambda: state.colab)
    monkeypatch.setattr(_support, "_install", install)
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "nuox", nuox)
    return state


def test_local_cpu_profile_remains_cpu_on_gpu_host(runtime, capsys):
    runtime.hardware_gpu = True

    assert _support.setup("beginner") == _support.ROOT

    assert runtime.environ["JAX_PLATFORMS"] == "cpu"
    runtime.synchronize.assert_called_once()
    assert runtime.installs == runtime.removals == []
    assert "Ready" in capsys.readouterr().out


def test_explicit_gpu_requires_compatible_plugin_in_local_environment(runtime):
    runtime.hardware_gpu = True

    with pytest.raises(_support.TutorialSetupError, match=r"Install jax\[cuda12\]"):
        _support.setup("beginner", device="gpu")

    assert runtime.installs == runtime.removals == []
    runtime.jax.devices.assert_not_called()


@pytest.mark.parametrize("tutorial,profile", [
    ("beginner", "requirements.txt"),
    ("llm_editing", "requirements-llm.txt"),
])
def test_colab_installs_lesson_dependencies_without_replacing_host_kernel(
    runtime, tutorial, profile
):
    runtime.colab = True
    runtime.versions.update(_profile_versions(profile))
    runtime.versions.update(jax="0.0.0", torch="2.8.0")

    _support.setup(tutorial)

    assert runtime.installs, "An incompatible numerical stack should be repaired in Colab."
    installed = {Requirement(argument).name.lower()
                 for arguments in runtime.installs for argument in arguments}
    assert {"jax", "jaxlib", "optax", "flax"} <= installed
    assert not installed.intersection({"ipython", "ipykernel", "nbformat", "nbclient", "nbconvert"})
    if tutorial == "llm_editing":
        assert {"easydel", "transformers"} <= installed


@pytest.mark.parametrize("device,hardware_gpu,install", [
    ("cpu", False, None),
    ("gpu", True, None),
    ("cpu", False, True),
])
def test_local_conflicting_cuda_plugins_are_never_removed(
    runtime, device, hardware_gpu, install
):
    runtime.hardware_gpu = hardware_gpu
    runtime.versions.update({"jax-cuda12-plugin": "0.8.2", "jax-cuda13-plugin": "0.8.2"})

    with pytest.raises(_support.TutorialSetupError, match="fresh|clean"):
        _support.setup("beginner", device=device, install=install)

    assert runtime.removals == []
    runtime.jax.devices.assert_not_called()


@pytest.mark.parametrize("gpu", [False, True])
def test_managed_colab_removes_only_conflicting_cuda_profiles(runtime, gpu):
    runtime.colab = True
    runtime.hardware_gpu = gpu
    runtime.versions.update({
        "jax-cuda12-plugin": "0.8.1", "jax-cuda12-pjrt": "0.8.1",
        "jax-cuda13-plugin": "0.8.2", "jax-cuda13-pjrt": "0.8.2",
    })

    _support.setup("beginner")

    removed = {package for packages in runtime.removals for package in packages}
    expected = {"jax-cuda13-plugin", "jax-cuda13-pjrt"}
    if gpu:
        assert runtime.versions["jax-cuda12-plugin"] == "0.8.2"
        assert runtime.environ["JAX_PLATFORMS"] == "cuda"
    else:
        expected.update({"jax-cuda12-plugin", "jax-cuda12-pjrt"})
        assert runtime.environ["JAX_PLATFORMS"] == "cpu"
    assert removed == expected
    runtime.synchronize.assert_called_once()


def test_colab_requires_restart_if_conflicting_plugins_were_already_loaded(runtime):
    runtime.colab = True
    runtime.environ["JAX_PLATFORMS"] = "cpu"
    runtime.modules["jax"] = runtime.jax
    runtime.versions["jax-cuda12-plugin"] = "0.8.2"

    with pytest.raises(_support.TutorialSetupError, match="Restart the runtime"):
        _support.setup("beginner")

    assert runtime.removals
    runtime.jax.devices.assert_not_called()


def test_gpu_preflight_checks_jax_device_not_only_hardware(runtime):
    runtime.hardware_gpu = True
    runtime.versions["jax-cuda12-plugin"] = "0.8.2"
    runtime.reported_platform = "cpu"

    with pytest.raises(_support.TutorialSetupError, match="JAX did not initialize a GPU"):
        _support.setup("beginner", device="gpu")
