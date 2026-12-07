import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ROOT = Path(__file__).resolve().parent
RUST_ROOT = ROOT / "native" / "rust"

ext_modules = [
    Pybind11Extension("qos_ir_core", ["qos_engine/ir/core_cpp/qir_core.cpp"], cxx_std=17),
    Pybind11Extension("qos_mp_core", ["qos_engine/runtime/multi_programmer/core_cpp/bundler.cpp"], cxx_std=17),
]


class NativeBuild(build_ext):
    """Build C++ PyBind11 extensions and the original Rust PyO3 core."""

    def run(self):
        super().run()
        cargo = shutil.which("cargo")
        if cargo is None:
            print("Warning: cargo unavailable; skipping qos_compiler_core")
            return

        env = os.environ.copy()
        if sysconfig.get_platform().startswith("macos"):
            existing = env.get("RUSTFLAGS", "")
            mac_link_flags = "-C link-arg=-undefined -C link-arg=dynamic_lookup"
            env["RUSTFLAGS"] = f"{existing} {mac_link_flags}".strip()

        subprocess.run(
            [cargo, "build", "--manifest-path", str(RUST_ROOT / "Cargo.toml"), "--release"],
            check=True,
            cwd=ROOT,
            env=env,
        )

        release = RUST_ROOT / "target" / "release"
        platform = sysconfig.get_platform()
        if platform.startswith("win"):
            source = release / "qos_compiler_core.dll"
        elif platform.startswith("macos"):
            source = release / "libqos_compiler_core.dylib"
        else:
            source = release / "libqos_compiler_core.so"

        if not source.exists():
            raise RuntimeError(f"Rust extension was not produced at {source}")

        suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        target = Path(self.get_ext_fullpath("qos_compiler_core")).with_name("qos_compiler_core" + suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


setup(ext_modules=ext_modules, cmdclass={"build_ext": NativeBuild})
