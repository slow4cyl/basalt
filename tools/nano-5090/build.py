"""Build the Nano programs. The default path never runs them or opens a model."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
NATIVE = "-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512"
CUDA = "-O3 -DNDEBUG -Xcompiler=-march=znver5,-mtune=znver5"
CLEAN_FLAGS = ("CFLAGS", "CXXFLAGS", "CUDAFLAGS", "CPPFLAGS", "LDFLAGS",
               "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CMAKE_TOOLCHAIN_FILE")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value):
    if re.fullmatch(r"[1-9][0-9]{0,3}", value):
        return int(value)
    raise argparse.ArgumentTypeError("expected a positive number of jobs (1 to 9999)")


def options(args):
    parser = argparse.ArgumentParser(
        prog="./build-nano", allow_abbrev=False,
        description="Build Mistral 5 Nano on Linux x86-64 for SM 120. The default requires AMD Zen 5.",
        epilog="Set CC, CXX, CUDACXX, GCC_AR and GCC_RANLIB to override the compiler suite.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--zen5", action="store_const", dest="mode", const="zen5",
                        help="target Zen 5 instructions and scheduling with LTO (default)")
    target.add_argument("--tune-only", action="store_const", dest="mode", const="tune-only",
                        help="prefer Zen 5 scheduling with the portable instruction baseline")
    target.add_argument("--portable", action="store_const", dest="mode", const="portable",
                        help="use Basalt's normal x86-64 CPU dispatch")
    target.add_argument("--profile", type=Path, metavar="PACK",
                        help="opt in to a fresh Zen 5 PGO and BOLT build with local GPU training")
    parser.add_argument("--pgo-only", action="store_true", help="omit BOLT in a --profile build")
    parser.add_argument("--bolt-runtime", type=Path, metavar="FILE",
                        help="matching libbolt_rt_instr.a for a --profile build")
    parser.add_argument("--jobs", type=positive, default=os.environ.get("JOBS", "8"),
                        help="parallel build jobs (JOBS or 8)")
    parser.add_argument("--lto-jobs", type=positive, default="6", help="GCC link jobs (default 6)")
    parser.add_argument("--plan", action="store_true",
                        help="print the commands without building, running programs or reading a pack")
    opts = parser.parse_args(args)
    if (opts.pgo_only or opts.bolt_runtime) and not opts.profile:
        parser.error("--pgo-only and --bolt-runtime apply only to --profile")
    if opts.pgo_only and opts.bolt_runtime:
        parser.error("--pgo-only cannot use --bolt-runtime")
    if opts.mode in ("portable", "tune-only") and opts.lto_jobs != 6:
        parser.error("--lto-jobs applies only to Zen 5 native builds")
    opts.mode = "profile" if opts.profile else opts.mode or "zen5"
    return opts


def tool(name, plan):
    require(name and not any(c in name for c in "\r\n;"), "invalid tool path")
    path = shutil.which(name)
    if path:
        return os.path.abspath(path)
    require(plan, f"cannot find {name!r} on PATH")
    return name


def compiler_suite(plan):
    def choose(key, default):
        return tool(os.environ.get(key, default), plan)

    nvcc = "nvcc"
    if "CUDACXX" not in os.environ and not shutil.which(nvcc):
        for home in [os.environ.get("CUDA_PATH"), "/usr/local/cuda", "/opt/cuda"]:
            if home and (Path(home) / "bin/nvcc").is_file():
                nvcc = str(Path(home) / "bin/nvcc")
                break
    return dict(cc=choose("CC", "gcc"), cxx=choose("CXX", "g++"), nvcc=choose("CUDACXX", nvcc),
                ar=choose("GCC_AR", "gcc-ar"), ranlib=choose("GCC_RANLIB", "gcc-ranlib"))


def configure(opts, suite, build, phase="plain"):
    cmd = ["cmake", "-S", ".", "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
           f"-DCMAKE_C_COMPILER={suite['cc']}", f"-DCMAKE_CXX_COMPILER={suite['cxx']}",
           f"-DCMAKE_CUDA_COMPILER={suite['nvcc']}", f"-DCMAKE_CUDA_HOST_COMPILER={suite['cxx']}",
           f"-DCMAKE_AR={suite['ar']}", f"-DCMAKE_RANLIB={suite['ranlib']}"]
    if opts.mode in ("zen5", "profile"):
        flags = f"{NATIVE} -flto={opts.lto_jobs} -fno-math-errno"
        if phase != "plain":
            require(phase in ("generate", "use") and opts.profile, "invalid profile phase")
            counters = ROOT / build / "profiles/gcc"
            flags += f" -fprofile-prefix-path={ROOT} -fprofile-{phase}={counters}"
            flags += (" -fprofile-update=atomic" if phase == "generate" else
                      " -fprofile-partial-training -Werror=coverage-mismatch")
            cmd += [f"-DCMAKE_PROJECT_INCLUDE={TOOLS / 'profile.cmake'}",
                    "-DCMAKE_EXE_LINKER_FLAGS_RELEASE=-Wl,--emit-relocs,--no-relax"]
        if phase != "generate":
            flags += " -fno-reorder-blocks-and-partition"
        cmd += [f"-DCMAKE_C_FLAGS_RELEASE={flags}", f"-DCMAKE_CXX_FLAGS_RELEASE={flags}",
                f"-DCMAKE_CUDA_FLAGS_RELEASE={CUDA}"]
    elif opts.mode == "tune-only":
        cmd += ["-DBASALT_HOST_TUNE=znver5"]
    return cmd + ["-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DCMAKE_CUDA_ARCHITECTURES=120-real",
                  "-DBUILD_TESTING=ON", "-DBASALT_BUILD_BENCH=OFF", "-DBASALT_MODELS=mistral5",
                  "-DBASALT_NVTX=OFF", "-DBASALT_PYTHON_ENV=OFF", "-DBASALT_CUDA_RUNPATH=ON"]


def source_stamp(build):
    header = (ROOT / build / "stamp/basalt_git.h").read_text()
    stamp = re.fullmatch(r'#define BASALT_BENCH_GIT "([0-9a-f]{10,40}|unknown)"\n'
                         r'#define BASALT_BENCH_DIRTY ([01])\n', header)
    require(stamp, "invalid engine stamp")
    if not (ROOT / ".git").exists():
        pin = json.loads((TOOLS / "revision.json").read_text())
        require(stamp[1] == pin["commit"][:10], "archive has an unexpected engine stamp")
    return stamp[1] + ("-dirty" if stamp[2] == "1" else "")


def build_cmd(opts, build, *targets):
    return ["cmake", "--build", str(build), "--parallel", str(opts.jobs), "--target", *targets]


def run(opts, cmd, **kwargs):
    print("+", shlex.join(map(str, cmd)), flush=True)
    if not opts.plan:
        subprocess.run(cmd, cwd=ROOT, check=True, **kwargs)


@contextlib.contextmanager
def workspace(opts, path, signature):
    if opts.plan:
        yield
        return
    require(sys.platform == "linux" and os.uname().machine == "x86_64", "requires Linux x86-64")
    import fcntl
    bad = [name for name in CLEAN_FLAGS if os.environ.get(name)]
    require(not bad, "unset flags before building here: " + ", ".join(bad))
    require(";" not in str(ROOT) and "\n" not in str(ROOT), "use a simple source path")
    require((ROOT / ".github/workflows/release.yml").is_file(), "extract the full source with .github")
    tool("cmake", False)
    require(shutil.which("ninja") or shutil.which("ninja-build"), "Ninja is required")
    lock = os.open(ROOT, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out, folder = ROOT / "bin", ROOT / path
        marker = folder / "nano-options.json"
        require(not any(p.is_symlink() for p in (out, folder, marker)), "use a fresh source directory")
        require(not any(p.is_symlink() for p in out.glob("basalt*")), "symlink in bin")
        if marker.is_file() and not opts.profile:
            require(json.loads(marker.read_text()) == signature, "changed settings, use a fresh checkout")
        else:
            require(not folder.exists() and not any(out.glob("basalt*")),
                    "this build would mix artifacts, use a fresh checkout or extraction")
            folder.mkdir()
            marker.write_text(json.dumps(signature, indent=2) + "\n")
        yield
    finally:
        os.close(lock)


def main(args):
    opts = options(args)
    os.chdir(ROOT)
    build = Path("build-nano-" + opts.mode)
    suite = compiler_suite(opts.plan)
    if opts.profile:
        from profile_build import profile
        profile(opts, suite, build)
    else:
        config = configure(opts, suite, build)
        with workspace(opts, build, config):
            run(opts, config)
            run(opts, build_cmd(opts, build, "basalt", "basalt-bench", "basalt-device"))
            if not opts.plan:
                print("Built bin/basalt and bin/basalt-bench for", opts.mode, source_stamp(build))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"build-nano: {error}")
