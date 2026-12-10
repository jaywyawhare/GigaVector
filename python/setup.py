import shutil
import subprocess
from pathlib import Path
import os
import sys
import glob

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.sdist import sdist as _sdist

# Directory inside the python/ tree where C sources are bundled for sdist builds.
_CSRC_DIR = Path(__file__).resolve().parent / "_csrc"


def _find_repo_root() -> Path:
    """Locate the directory containing CMakeLists.txt.

    Handles two layouts:
      - git checkout: setup.py lives in <repo>/python/, CMakeLists.txt is at <repo>/
      - sdist:        C sources are bundled into python/_csrc/ by the custom sdist command
    """
    setup_dir = Path(__file__).resolve().parent
    for candidate in [setup_dir.parent, _CSRC_DIR]:
        if (candidate / "CMakeLists.txt").exists():
            return candidate
    raise FileNotFoundError(
        "CMakeLists.txt not found. When building on Windows from an sdist, "
        "the sdist must have been created from a full git checkout so that C "
        "sources are bundled inside _csrc/."
    )


def _cmake_generator(env: dict) -> str:
    """Return the CMake generator to use on Windows, or '' to let CMake decide.

    Prefer MSVC (Visual Studio) over MinGW to avoid shipping MinGW runtime DLLs
    (libgcc_s_seh-1.dll, libwinpthread-1.dll, etc.) alongside the package.
    Users can always override via the CMAKE_GENERATOR environment variable.
    """
    forced = env.get("CMAKE_GENERATOR", "")
    if forced:
        return forced

    # If MSVC cl.exe is on PATH (or a VS dev-prompt set VCINSTALLDIR /
    # VCToolsInstallDir), let CMake auto-select the Visual Studio generator.
    if shutil.which("cl") or env.get("VCINSTALLDIR") or env.get("VCToolsInstallDir"):
        return ""  # CMake will pick the VS generator automatically

    # No MSVC found - fall back to MinGW Makefiles if gcc is available.
    if shutil.which("gcc") or shutil.which("mingw32-make"):
        return "MinGW Makefiles"

    return ""  # let CMake figure it out


def _simd_level(env: dict) -> str:
    """SIMD baseline for the bundled library: portable unless GV_SIMD says otherwise."""
    level = env.get("GV_SIMD", "portable").strip() or "portable"
    if level not in ("portable", "avx2", "native"):
        raise ValueError(f"GV_SIMD must be portable, avx2 or native, not {level!r}")
    return level


class BuildPyWithMake(build_py):
    """Build the shared library (or take GV_PREBUILT_LIB) and copy it into the package."""

    def run(self):
        setup_dir = Path(__file__).resolve().parent
        pkg_dir = setup_dir / "src" / "gigavector"
        if os.name == "nt":
            lib_filename = "GigaVector.dll"
        elif sys.platform == "darwin":
            lib_filename = "libGigaVector.dylib"
        else:
            lib_filename = "libGigaVector.so"

        package_lib_path = pkg_dir / lib_filename
        env = os.environ.copy()
        simd = _simd_level(env)
        lib_path = None
        prebuilt = env.get("GV_PREBUILT_LIB", "").strip()

        if prebuilt:
            lib_path = Path(prebuilt).resolve()
            if not lib_path.exists():
                raise FileNotFoundError(f"GV_PREBUILT_LIB={prebuilt} does not exist")
            self.announce(f"Using GV_PREBUILT_LIB={lib_path}", level=3)
        elif os.name == "nt":
            self.announce("Building GigaVector shared library via CMake (Windows)", level=3)
            repo_root = _find_repo_root()
            build_dir = setup_dir / "build-cmake-py"
            build_dir.mkdir(parents=True, exist_ok=True)

            extra_cflags = env.get("HARDENING_FLAGS", "").strip()
            cmake_c_flags = env.get("CMAKE_C_FLAGS", "").strip()
            combined_c_flags = " ".join([x for x in [cmake_c_flags, extra_cflags] if x])

            cmake_gen = _cmake_generator(env)
            is_multi_config = not cmake_gen or cmake_gen.startswith(
                ("Visual Studio", "Ninja Multi-Config", "Xcode"))

            cmake_args = [
                "cmake", "-S", str(repo_root), "-B", str(build_dir),
                "-DBUILD_TESTS=OFF", "-DBUILD_BENCHMARKS=OFF", f"-DGV_SIMD={simd}",
            ]
            if cmake_gen:
                cmake_args += ["-G", cmake_gen]
            if not is_multi_config:
                cmake_args += ["-DCMAKE_BUILD_TYPE=Release"]
            if combined_c_flags:
                cmake_args.append(f"-DCMAKE_C_FLAGS={combined_c_flags}")

            subprocess.check_call(cmake_args, env=env)

            build_cmd = ["cmake", "--build", str(build_dir), "--target", "GigaVector"]
            if is_multi_config:
                build_cmd += ["--config", "Release"]
            subprocess.check_call(build_cmd, env=env)

            candidates = [
                build_dir / "Release" / "GigaVector.dll",
                build_dir / "GigaVector.dll",
                build_dir / "libGigaVector.dll",
            ]
            lib_path = next((p for p in candidates if p.exists()), None)
            if lib_path is None:
                raise FileNotFoundError(f"{lib_filename} not found after CMake build in {build_dir}")
        else:
            repo_root = _find_repo_root()
            if not (repo_root / "Makefile").exists():
                raise FileNotFoundError(f"Makefile not found in {repo_root}; cannot build {lib_filename}")
            build_dir = setup_dir / "build-make-py"
            self.announce(f"Building GigaVector shared library via make (GV_SIMD={simd})", level=3)
            make_args = ["make", "-C", str(repo_root), "lib",
                         f"BUILD_DIR={build_dir}", f"GV_SIMD={simd}"]
            env.pop("SIMD_FLAGS", None)
            if env.get("GV_SIMD_FLAGS") is not None:
                make_args.append(f"SIMD_FLAGS={env['GV_SIMD_FLAGS']}")
            jobs = os.cpu_count() or 1
            make_args.insert(1, f"-j{jobs}")
            subprocess.check_call(make_args, env=env)
            lib_path = build_dir / "lib" / lib_filename
            if not lib_path.exists():
                raise FileNotFoundError(f"{lib_filename} not found after make in {build_dir}")

        package_lib_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lib_path, package_lib_path)
        self.announce(f"Copied {lib_path} -> {package_lib_path}", level=3)

        super().run()


_PREBUILT_LIBS = ("libGigaVector.so", "libGigaVector.dylib", "GigaVector.dll")


class sdist(_sdist):
    """Bundle the C sources and build files so any platform can build from source."""

    def run(self):
        repo_root = Path(__file__).resolve().parent.parent
        try:
            if (repo_root / "CMakeLists.txt").exists():
                if _CSRC_DIR.exists():
                    shutil.rmtree(_CSRC_DIR)
                shutil.copytree(repo_root / "src", _CSRC_DIR / "src")
                shutil.copytree(repo_root / "include", _CSRC_DIR / "include")
                (_CSRC_DIR / "scripts").mkdir(parents=True, exist_ok=True)
                shutil.copy2(repo_root / "scripts" / "gen_exports.py",
                             _CSRC_DIR / "scripts" / "gen_exports.py")
                shutil.copy2(repo_root / "CMakeLists.txt", _CSRC_DIR / "CMakeLists.txt")
                shutil.copy2(repo_root / "Makefile", _CSRC_DIR / "Makefile")
            super().run()
        finally:
            if _CSRC_DIR.exists():
                shutil.rmtree(_CSRC_DIR)

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        for name in _PREBUILT_LIBS:
            stale = Path(base_dir) / "src" / "gigavector" / name
            if stale.exists() or stale.is_symlink():
                stale.unlink()


class bdist_wheel(_bdist_wheel):
    def initialize_options(self):
        super().initialize_options()
        # Force a platform wheel; we bundle native binaries.
        self.root_is_pure = False

    def finalize_options(self):
        super().finalize_options()
        # This wheel bundles a native ELF shared library (libGigaVector.so),
        # so it must not be tagged as "py3-none-any".
        self.root_is_pure = False


setup(cmdclass={
    "build_py": BuildPyWithMake,
    "bdist_wheel": bdist_wheel,
    "sdist": sdist,
})
