"""Build a Nano source release from Git objects. No checkout, network or publication."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

R3_RELEASE = "f28030cbf5658a9da552e3c6a11888d605406dd1"
R4 = "aa0ba983f59fe6fe0f8f855934a03d5228559f32"
TREE4 = "8898e8803993dde5972c3c1897ede59e44f17bf7"
R4_RELEASE = "32453104275d7f3660663404d1484ce74e970423"
R5 = "4b813b7854021d10264069b00a462543cc4e0af9"
TREE5 = "3e757dfa6c33721515ba56291fe56e0500d1f249"
R5_NATIVE = "d0a61204ee1e85c17a0bf85e3394d01db6153887"
R5_RELEASE = "8a493d54f1e1345b06df9ba516a2af56e94a9955"
R6 = "22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2"
TREE6 = "d9b7e3b6c01a0ad92fce949c97e74174be1fd423"
R6_RELEASE = "24fce2df61f2605dd8dfa214f5516491bdadd5fd"
R9_NATIVE = "c5be6658e4ca60c8338bc390ebd81b58ae6b05a9"
R9 = "b8fded2db0a836b86cde653cc2a679d930519d9f"
TREE9 = "5da8285732af4a365c840f697f86617ae61b9b64"
PIN = "tools/nano-5090/revision.json"
GUIDE = "docs/mistral5-nano-5090"
REPO = "https://github.com/slow4cyl/basalt-zen5-5090-nano"
UPSTREAM = "https://github.com/jesdga95/basalt"
BASE = "14a54d72362ff3c92d15acc19fd3054cf20bc3b6"
EARLIER = "21ad71dc9f66421bc39b750d02fb64e816d226e8"
R3 = "104b9ae2584fc3d3db9509ff756c1358cc4d2b1c"
TREE = "f97158c319fac933fd06897cb74c2d4d60bea054"
MAIN = "d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2"
DIAGNOSTIC = "nano-bf16-attention.patch"
CONFIGS = ("nano-64k.json", "nano-1m.json")
DEFAULTS = ("upstream-results.json", "upstream-runs.csv", "measurements.json", "benchmarks.json", "context.csv",
            "serve-results.json", "candidate-checks.json", "checks.json", "r4-checks.json",
            "r5-checks.json", "r5-comparison.json", "r5-requests.csv",
            "r6-checks.json", "r6-comparison.json", "r6-requests.csv",
            "r9-checks.json", "r9-comparison.json", "r9-requests.csv", "r9-attributions.json")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024**2), b""):
            h.update(buf)
    return h.hexdigest()


GIT_ENV = dict(PATH=os.environ["PATH"], LC_ALL="C", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_NO_LAZY_FETCH="1")


def git(repo, *args, data=None):
    return subprocess.check_output(["git", "-C", repo, *args], env=GIT_ENV, input=data)


def text(repo, *args):
    return git(repo, *args).decode().strip()


def private_index(repo, rev, tmp):
    commit = text(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}")
    objects = Path(text(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects"))
    require(objects.is_absolute() and "\n" not in str(objects), "invalid object store")
    db = tmp / "index.git"
    git(tmp, "init", "--bare", "--quiet", "--template=", db)
    (db / "objects/info/alternates").write_text(str(objects) + "\n")
    for base in (BASE, EARLIER, R3):
        git(db, "merge-base", "--is-ancestor", base, commit)
    require(text(db, "rev-parse", R3 + "^{tree}") == TREE, "unexpected R3 source tree")
    pin = None
    anchor = R3
    if commit != R3_RELEASE:
        git(db, "merge-base", "--is-ancestor", R3_RELEASE, R4)
        git(db, "merge-base", "--is-ancestor", R4, commit)
        pin = json.loads(git(db, "show", f"{commit}:{PIN}"))
        require(text(db, "rev-parse", R4 + "^{tree}") == TREE4, "unexpected R4 source tree")
        if pin["commit"] in (R5, R6, R9):
            git(db, "merge-base", "--is-ancestor", R4_RELEASE, R5_NATIVE)
            git(db, "merge-base", "--is-ancestor", R5, commit)
            r5 = pin if pin["commit"] == R5 else json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
            require(r5["commit"] == R5 and text(db, "rev-parse", R5 + "^") == R5_NATIVE
                    and r5["native_commit"] == R5_NATIVE
                    and text(db, "rev-parse", R5_NATIVE + "^{tree}") == r5["native_tree"]
                    and text(db, "rev-parse", R5 + "^{tree}") == r5["tree"] == TREE5,
                    "unexpected R5 source tree")
            anchor = R5
            if pin["commit"] in (R6, R9):
                git(db, "merge-base", "--is-ancestor", R5, R5_RELEASE)
                git(db, "merge-base", "--is-ancestor", R5_RELEASE, R6)
                git(db, "merge-base", "--is-ancestor", R6, commit)
                r6 = pin if pin["commit"] == R6 else json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
                require(r6["commit"] == r6["native_commit"] == R6 and text(db, "rev-parse", R6 + "^{tree}") ==
                        r6["native_tree"] == r6["tree"] == TREE6, "unexpected R6 source tree")
                anchor = R6
                if pin["commit"] == R9:
                    git(db, "merge-base", "--is-ancestor", R6_RELEASE, R9_NATIVE)
                    git(db, "merge-base", "--is-ancestor", R9, commit)
                    require(text(db, "rev-parse", R9 + "^") == pin["native_commit"] == R9_NATIVE
                            and text(db, "rev-parse", R9_NATIVE + "^{tree}") == pin["native_tree"]
                            and text(db, "rev-parse", R9 + "^{tree}") == pin["tree"] == TREE9,
                            "unexpected R9 source tree")
                    anchor = R9
        else:
            require(pin["commit"] == R4 and pin["tree"] == TREE4, "unexpected R4 revision")
            anchor = R4
    changed = git(db, "diff", "--no-renames", "--name-only", "-z", anchor, commit).decode().split("\0")
    for name in filter(None, changed):
        require(name.startswith(("docs/", "assets/", "tools/nano-5090/", ".github/")) or
                name in {"build-nano", "README.md", ".gitignore", ".gitattributes", ".dockerignore",
                         "tools/check_file_lines.py", "cmake/git_stamp.cmake"}, f"review changes outside release material: {name}")
    return db, commit, pin


def listing(db, commit):
    files = {}
    for rec in git(db, "ls-tree", "-rz", commit).split(b"\0"):
        if not rec:
            continue
        info, name = rec.decode().split("\t", 1)
        mode, kind, oid = info.split()
        require(mode in ("100644", "100755") and kind == "blob", f"unexpected Git entry {name}")
        require(not name.startswith(("/", "bin/", "build/", ".venv/", "models/")) and
                ".." not in name.split("/") and not name.endswith((".basalt", ".gcda", ".fdata", ".o", ".pyc")),
                f"unintended file {name}")
        files[name] = (int(mode, 8) & 0o777, oid)
    for name in ("LICENSE", "THIRD_PARTY_LICENSES", "build-nano", ".github/workflows/release.yml",
                 "tools/nano-5090/build.py", "tools/nano-5090/profile.cmake", "tools/nano-5090/profile_build.py",
                 "tools/nano-5090/train.py", f"{GUIDE}/build.md", f"{GUIDE}/profiles.md",
                 f"{GUIDE}/upstream-results.json", f"{GUIDE}/{DIAGNOSTIC}"):
        require(name in files, f"missing committed file {name}")
    require(files["build-nano"][0] == 0o755, "build-nano must be executable in Git")
    workflow = git(db, "show", commit + ":.github/workflows/release.yml")
    require(re.search(rb'^  CUDA_VERSION: "13\.0\.', workflow, re.M), "check the CUDA minimum in release.yml")
    return files


def archive(db, commit, files, path, stem, pin):
    inputs = {}
    command = ["git", "-C", db, "-c", "tar.umask=0022", "archive", "--format=tar", "--prefix=" + stem + "/", commit]
    with path.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=6, mtime=0) as z:
        with subprocess.Popen(command, env=GIT_ENV, stdout=subprocess.PIPE) as proc:
            shutil.copyfileobj(proc.stdout, z, length=1024**2)
            require(proc.wait() == 0, "git archive failed")
    remaining = files.copy()
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            require((member.name == stem or member.name.startswith(stem + "/")) and
                    ".." not in member.name.split("/"), "unexpected archive path")
            if member.isdir():
                continue
            name = member.name[len(stem) + 1:]
            require(member.isfile() and name in remaining, f"unexpected archive member {name}")
            mode, oid = remaining.pop(name)
            require(member.mode & 0o777 == mode, f"archive mode changed for {name}")
            h = hashlib.sha1(f"blob {member.size}\0".encode(), usedforsecurity=False)
            digest = hashlib.sha256()
            with tar.extractfile(member) as source:
                for block in iter(lambda: source.read(1024**2), b""):
                    h.update(block)
                    digest.update(block)
            require(h.hexdigest() == oid, f"archive content changed for {name}")
            if name in ("CMakeLists.txt", "CMakePresets.json") or name.startswith(
                    ("cmake/", "src/", "include/", "data/", "serve/")):
                inputs[name] = digest.hexdigest()
        require(tar.pax_headers.get("comment") == commit and not remaining, "incomplete source archive")
    if pin:
        data = "".join(f"{inputs[name]}  {name}\n" for name in sorted(inputs))
        require(hashlib.sha256(data.encode()).hexdigest() == pin["inputs_sha256"], "archive engine inputs changed")


def apply(db, base, patch):
    git(db, "read-tree", base)
    git(db, "apply", "--cached", "--whitespace=error", "-", data=patch)
    return text(db, "write-tree")


def update_patches(db, directory, result, number, base, full, revision):
    credits = [f"{', '.join([row['author'], *row.get('coauthors', [])])} — {row['scope']}\n  {row['pull']} at {row['source_commit']}"
               for row in revision["contributions"]]
    if number == 9:
        credits += ["", "Integration and benchmarks by slow4cyl with OpenAI Codex.",
                    "Pinnacle artwork generated with OpenAI image generation via Codex.",
                    f"Credits and notices {REPO}/blob/{full}/{GUIDE}/credits.md",
                    f"Source ledger {REPO}/blob/{full}/{GUIDE}/r9-attributions.json"]
    for name, target in ((f"nano-r{number}.patch", revision["commit"]), (f"nano-r{number}-source.patch", full)):
        patch = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    base, target)
        tree = text(db, "rev-parse", target + "^{tree}")
        header = [f"Basalt Nano on Zen 5 and RTX 5090 · {name}", f"Base {REPO}/commit/{base}",
                  f"Target {REPO}/commit/{target}", f"Target tree {tree}", "", *credits, "", ""]
        patch = "\n".join(header).encode() + patch
        require(apply(db, base, patch) == tree, f"incorrect tree for {name}")
        require(not re.search(rb"^\+.*(?:/(?:home|Users)/[^/\s]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----)", patch, re.M),
                f"review machine-specific additions in {name}")
        (directory / name).write_bytes(patch)
        result[name] = dict(base_commit=base, result_commit=target, result_tree=tree)


def patches(db, commit, directory, pin):
    result = {}
    for name, base in (("nano-engine.patch", BASE), ("nano-r3.patch", EARLIER)):
        patch = git(db, "diff", "--full-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                    base, R3)
        require(apply(db, base, patch) == TREE, f"{name} did not recreate the R3 tree")
        path = directory / name
        path.write_bytes(patch)
        if base == EARLIER:
            require(sha(path) == "25ed0808192f9ccb97eeed3e94d83184640fe7faf22e4ff832f6bc5afedae783",
                    "release build patch differs from the R3 record")
        result[name] = dict(base_commit=base, result_tree=TREE)
    if pin:
        for info in result.values():
            info["result_commit"] = R3
        if pin["commit"] in (R5, R6, R9):
            r4 = json.loads(git(db, "show", f"{R4_RELEASE}:{PIN}"))
            update_patches(db, directory, result, 4, R3_RELEASE, R4_RELEASE, r4)
            if pin["commit"] in (R6, R9):
                r5 = json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
                update_patches(db, directory, result, 5, R4_RELEASE, R5_RELEASE, r5)
                if pin["commit"] == R9:
                    r6 = json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
                    update_patches(db, directory, result, 6, R5_RELEASE, R6_RELEASE, r6)
                    update_patches(db, directory, result, 9, R6_RELEASE, commit, pin)
                else:
                    update_patches(db, directory, result, 6, R5_RELEASE, commit, pin)
            else:
                update_patches(db, directory, result, 5, R4_RELEASE, commit, pin)
        else:
            update_patches(db, directory, result, 4, R3_RELEASE, commit, pin)
    bf16 = git(db, "show", f"{commit}:{GUIDE}/{DIAGNOSTIC}")
    require(apply(db, R3, bf16) == "a8fa2ecb886e2b1d19c768ef640e6614b68928b7", "unexpected BF16 patch")
    diagnostic_tree = apply(db, commit, bf16)
    (directory / DIAGNOSTIC).write_bytes(bf16)
    result[DIAGNOSTIC] = dict(base_commit=commit, result_tree=diagnostic_tree, optional=True, measured=False)
    return result


def assets(db, commit, files, directory, extras):
    names = {key: None for key in (*CONFIGS, *DEFAULTS) if f"{GUIDE}/{key}" in files}
    for item in extras:
        name, sep, file = item.partition("=")
        require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:csv|json)", name)
                and name != "source.json", "pass --asset NAME.json or --asset NAME.csv[=FILE]")
        require(name not in names or names[name] is None, f"duplicate external asset {name}")
        names[name] = Path(file) if sep else None
    for name, source in names.items():
        blob = f"{GUIDE}/{name}"
        stored = git(db, "show", f"{commit}:{blob}") if blob in files else None
        if source is None:
            require(stored, f"missing asset {blob}")
            data = stored
        else:
            require(source.is_file() and not source.is_symlink(), f"expected a regular file for {name}")
            data = source.read_bytes()
            require(data and (stored is None or stored == data), f"external asset differs from committed {name}")
        require(not re.search(rb"/(?:home|Users)/[^/\s]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----", data),
                f"review machine-specific content in {name}")
        if name.endswith(".json"):
            parsed = json.loads(data)
            if name in CONFIGS:
                require(parsed["server"]["host"] == "127.0.0.1" and len(parsed["models"]) == 1 and
                        parsed["models"][0]["model"] == "./model.basalt", f"unsafe config template {name}")
        (directory / name).write_bytes(data)
    require(set(CONFIGS) <= set(names), "missing one or both model templates")


def r9_assets(db, commit, files, dist, pin):
    for name in ("r9.md", "credits.md", "credits-r6.md", "r9-attributions.json", "r9-checks.json",
                 "r9-comparison.json", "r9-requests.csv", "images/r9-desktop.jpg", "images/r9-mobile.jpg"):
        require(f"{GUIDE}/{name}" in files, f"missing R9 material {name}")
    for name in CONFIGS:
        model = json.loads((dist / name).read_bytes())["models"][0]
        require(model["fit-max-tokens"] is True and model["vision"] == "off"
                and model["max-context"] == (65536 if name == "nano-64k.json" else 1048576),
                f"unexpected profile defaults in {name}")
    checks = json.loads((dist / "r9-checks.json").read_bytes())
    comparison = json.loads((dist / "r9-comparison.json").read_bytes())
    for item in (checks, comparison):
        require((item["baseline"], item["native"], item["server"]) == (R6, R9_NATIVE, R9),
                "unexpected R9 measurement revisions")
    credits = dist / "R9-CREDITS.md"
    credits.write_bytes(git(db, "show", f"{commit}:{GUIDE}/credits.md"))
    ledger = dist / "r9-attributions.json"
    require(sha(credits) == pin["attributions"]["credits_sha256"]
            and sha(ledger) == pin["attributions"]["ledger_sha256"], "credits changed since revision pin")
    records = json.loads(ledger.read_bytes())
    require(records["scope"]["source"] == R9 and records["scope"]["native_source"] == R9_NATIVE
            and records["scope"]["previous_release"]["commit"] == R6_RELEASE, "unexpected attribution scope")
    require({row["integrated"] for row in pin["contributions"]} ==
            set(text(db, "rev-list", f"{R6_RELEASE}..{R9}").splitlines()), "incomplete R9 commit credits")
    ports = {row["pull"]: row for row in pin["contributions"]}
    for entry in records["ports_since_r6"]:
        contribution = ports[entry["pr"]]
        require(contribution["source_commit"] in entry["applied_sources"]
                and entry["integrated"] == contribution["integrated"]
                and entry["author"] in contribution["author"], f"inconsistent credit for {entry['pr']}")
    for entry in records["license_and_source_files"]:
        data = git(db, "show", f"{commit}:{entry['path']}")
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"review notices in {entry['path']}")


def package(args):
    out = args.out.absolute()
    require(out.parent.is_dir() and not os.path.lexists(out), "use a new destination in an existing directory")
    with tempfile.TemporaryDirectory(prefix=".nano-", dir=out.parent) as staging:
        tmp = Path(staging)
        db, commit, pin = private_index(args.repo, args.commit, tmp)
        files = listing(db, commit)
        dist = tmp / "dist"
        dist.mkdir()
        ids = patches(db, commit, dist, pin)
        assets(db, commit, files, dist, args.asset)
        comparisons = json.loads((dist / "upstream-results.json").read_bytes())
        a, b = (comparisons["binaries"][k] for k in ("upstream", "preview"))
        require(a["commit"] == MAIN and b["commit"] == R3 and b["tree"] == TREE and
                a["cmake"] == b["cmake"] and a["build"] == b["build"], "native comparison mismatch")
        edition = {R4: 4, R5: 5, R6: 6, R9: 9}[pin["commit"]] if pin else 3
        if edition == 9:
            r9_assets(db, commit, files, dist, pin)
        stem = f"basalt-zen5-5090-nano-0.11.0.{edition}"
        tar = dist / (stem + ".tar.gz")
        archive(db, commit, files, tar, stem, pin)
        manifest = {
            "name": "Mistral 5 Nano on Basalt for Zen 5 and RTX 5090", "tag": f"v0.11.0-zen5-5090-nano.{edition}", "version": "0.11.0",
            "date": "2026-12-25", "repository": REPO, "branch": args.branch, "release_commit": commit,
            "release_tree": text(db, "rev-parse", commit + "^{tree}"), "archive": tar.name,
            "upstream": dict(repository=UPSTREAM, release="v0.11.0", commit=BASE),
            "comparison_upstream": dict(repository=UPSTREAM, commit=MAIN, tree=a["tree"]),
            "tested_commit": R3, "tested_tree": TREE, "patches": ids,
            "pack": comparisons["model"], "included_weights": False, "included_binaries": False,
            "native_build": dict(pgo=False, bolt=False, engine_sha256=b["basalt_sha256"],
                                 bench_sha256=b["bench_sha256"], details="upstream-results.json"),
            "profiled_build": dict(pgo=True, bolt=True,
                engine_sha256="532681f94a29ebbf3e2f7949345cf8ac1a2ab4e6145590b504ffbce4343bfc18",
                details=GUIDE + "/profiles.md"),
            "platform": dict(host="AMD EPYC 4585PX", ram_GiB=48, gpu="NVIDIA GeForce RTX 5090",
                             gpu_power_limit_W=600, sm="120-real", os="CachyOS 7.4.0-3-cachyos-epyc-nano-bb",
                             driver="620.85.02", cuda="13.5.79", gcc="16.2.1", cmake="3.31.6"),
            "artifacts_sha256": {p.name: sha(p) for p in sorted(dist.iterdir())},
        }
        if pin:
            historical = ("comparison_upstream", "tested_commit", "tested_tree", "native_build",
                          "profiled_build", "platform")
            manifest["r3_reference"] = {key: manifest.pop(key) for key in historical}
            manifest.update(date=text(db, "show", "-s", "--format=%cs", commit),
                            engine_commit=pin["commit"], engine_tree=pin["tree"],
                            engine_inputs_sha256=pin["inputs_sha256"], contributions=pin["contributions"])
        if edition >= 5:
            manifest.update(native_commit=pin["native_commit"], native_tree=pin["native_tree"],
                            upgrade_from={5: R4_RELEASE, 6: R5_RELEASE, 9: R6_RELEASE}[edition],
                            previous_contributions=json.loads(
                                git(db, "show", f"{R4_RELEASE}:{PIN}"))["contributions"])
            for name in ("r5-checks.json", "r5-comparison.json", "r5-requests.csv"):
                require((dist / name).is_file(), f"missing R5 evidence {name}")
            checks = json.loads((dist / "r5-checks.json").read_bytes())
            require((checks["baseline"], checks["native"], checks["server"]) == (R4, R5_NATIVE, R5),
                    "unexpected R5 measurement revisions")
        if edition >= 6:
            r5 = json.loads(git(db, "show", f"{R5_RELEASE}:{PIN}"))
            manifest["previous_contributions"].extend(r5["contributions"])
            require(f"{GUIDE}/r6.md" in files, "missing R6 guide")
            for name in ("r6-checks.json", "r6-comparison.json", "r6-requests.csv"):
                require(f"{GUIDE}/{name}" in files and (dist / name).is_file(), f"missing R6 evidence {name}")
            checks = json.loads((dist / "r6-checks.json").read_bytes())
            require((checks["baseline"], checks["candidate"]) == (R5_NATIVE, R6),
                    "unexpected R6 measurement revisions")
        if edition == 9:
            r6 = json.loads(git(db, "show", f"{R6_RELEASE}:{PIN}"))
            manifest["previous_contributions"].extend(r6["contributions"])
            manifest["attributions"] = pin["attributions"]
            ledger = json.loads((dist / "r9-attributions.json").read_bytes())
            require(manifest["previous_contributions"] == ledger["previous_manifest_contributions"],
                    "inconsistent legacy contribution records")
        (dist / "source.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        sums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(dist.iterdir()))
        (dist / "SHA256SUMS").write_text(sums)
        require(not os.path.lexists(out), "destination appeared during packaging")
        dist.rename(out)
    print(f"{commit}   {len(files)} tracked files   {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--branch", default="zen5-5090-nano")
    parser.add_argument("--out", type=Path, required=True, help="new directory to create")
    parser.add_argument("--asset", action="append", default=[], metavar="NAME[=FILE]",
                        help="extra JSON or CSV from the guide, or a named local file")
    package(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        sys.exit(f"package: {error}")
