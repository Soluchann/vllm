# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ROCm WSL platform detection and GCN arch fallbacks."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def platforms_mod():
    import vllm.platforms as platforms

    return platforms


def _failing_amdsmi(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    amdsmi = MagicMock()
    amdsmi.amdsmi_init.side_effect = RuntimeError("amdsmi unavailable")
    monkeypatch.setitem(sys.modules, "amdsmi", amdsmi)
    return amdsmi


def test_rocm_plugin_uses_amdsmi_when_available(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    amdsmi = MagicMock()
    amdsmi.amdsmi_get_processor_handles.return_value = [object()]
    monkeypatch.setitem(sys.modules, "amdsmi", amdsmi)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: False)

    result = platforms_mod.rocm_platform_plugin()
    assert result == "vllm.platforms.rocm.RocmPlatform"
    amdsmi.amdsmi_init.assert_called()
    amdsmi.amdsmi_shut_down.assert_called()


def test_rocm_wsl_hip_fallback_when_amdsmi_fails(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    _failing_amdsmi(monkeypatch)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: True)
    monkeypatch.setattr(platforms_mod, "vllm_version_matches_substr", lambda _: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="6.3.0"),
            accelerator=SimpleNamespace(is_available=lambda: True),
        ),
    )

    assert platforms_mod.rocm_platform_plugin() == "vllm.platforms.rocm.RocmPlatform"


def test_rocm_wsl_skips_fallback_for_cuda_torch(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    _failing_amdsmi(monkeypatch)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: True)
    monkeypatch.setattr(platforms_mod, "vllm_version_matches_substr", lambda _: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip=None),
            accelerator=SimpleNamespace(is_available=lambda: True),
        ),
    )

    assert platforms_mod.rocm_platform_plugin() is None


def test_rocm_wsl_skips_fallback_when_accelerator_missing(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    _failing_amdsmi(monkeypatch)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: True)
    monkeypatch.setattr(platforms_mod, "vllm_version_matches_substr", lambda _: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="6.3.0"),
            accelerator=SimpleNamespace(is_available=lambda: False),
        ),
    )

    assert platforms_mod.rocm_platform_plugin() is None


def test_rocm_wsl_skips_fallback_for_cpu_build(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    _failing_amdsmi(monkeypatch)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: True)
    monkeypatch.setattr(
        platforms_mod, "vllm_version_matches_substr", lambda substr: substr == "cpu"
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="6.3.0"),
            accelerator=SimpleNamespace(is_available=lambda: True),
        ),
    )

    assert platforms_mod.rocm_platform_plugin() is None


def test_rocm_non_wsl_does_not_use_torch_fallback(
    monkeypatch: pytest.MonkeyPatch, platforms_mod
):
    _failing_amdsmi(monkeypatch)
    monkeypatch.setattr(platforms_mod, "in_wsl", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="6.3.0"),
            accelerator=SimpleNamespace(is_available=lambda: True),
        ),
    )

    assert platforms_mod.rocm_platform_plugin() is None


@pytest.fixture
def rocm_mod(monkeypatch: pytest.MonkeyPatch):
    """Import rocm.py with an env arch override so module load is safe."""
    monkeypatch.setenv("VLLM_ROCM_GCN_ARCH", "gfx1201")
    monkeypatch.setitem(sys.modules, "amdsmi", MagicMock())
    sys.modules.pop("vllm.platforms.rocm", None)
    return importlib.import_module("vllm.platforms.rocm")


def test_get_gcn_arch_env_override(rocm_mod, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_GCN_ARCH", "gfx1201")
    assert rocm_mod._get_gcn_arch() == "gfx1201"


def test_parse_gfx_arch_strips_feature_suffix(rocm_mod):
    assert rocm_mod._parse_gfx_arch("gfx1201:xnack-") == "gfx1201"
    assert rocm_mod._parse_gfx_arch("  Name: gfx1100  ") == "gfx1100"
    assert rocm_mod._parse_gfx_arch("not-an-arch") is None
    assert rocm_mod._parse_gfx_arch(None) is None


def test_get_gcn_arch_env_parses_noisy_value(rocm_mod, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_GCN_ARCH", " gfx1201:sramecc+ ")
    assert rocm_mod._get_gcn_arch() == "gfx1201"


def test_get_gcn_arch_torch_fallback(rocm_mod, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_ROCM_GCN_ARCH", raising=False)

    def boom():
        raise RuntimeError("amdsmi unavailable")

    monkeypatch.setattr(rocm_mod, "_query_gcn_arch_from_amdsmi", boom)
    props = SimpleNamespace(gcnArchName="gfx1100:sramecc+")
    monkeypatch.setattr(rocm_mod.torch.cuda, "get_device_properties", lambda idx: props)
    assert rocm_mod._get_gcn_arch() == "gfx1100"


def test_get_gcn_arch_rocminfo_fallback(rocm_mod, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_ROCM_GCN_ARCH", raising=False)

    def boom(*_args, **_kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(rocm_mod, "_query_gcn_arch_from_amdsmi", boom)
    monkeypatch.setattr(rocm_mod.torch.cuda, "get_device_properties", boom)
    monkeypatch.setattr(rocm_mod, "_query_gcn_arch_from_rocminfo", lambda: "gfx942")
    assert rocm_mod._get_gcn_arch() == "gfx942"


def test_query_gcn_arch_from_rocminfo_parses_gfx(
    rocm_mod, monkeypatch: pytest.MonkeyPatch
):
    class Result:
        returncode = 0
        stdout = "  Name:                    gfx1201\n"

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/rocminfo")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Result())
    assert rocm_mod._query_gcn_arch_from_rocminfo() == "gfx1201"


def test_get_gcn_arch_raises_when_all_fail(rocm_mod, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_ROCM_GCN_ARCH", raising=False)

    def boom(*_args, **_kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(rocm_mod, "_query_gcn_arch_from_amdsmi", boom)
    monkeypatch.setattr(rocm_mod.torch.cuda, "get_device_properties", boom)
    monkeypatch.setattr(rocm_mod, "_query_gcn_arch_from_rocminfo", boom)
    with pytest.raises(RuntimeError, match="VLLM_ROCM_GCN_ARCH"):
        rocm_mod._get_gcn_arch()
