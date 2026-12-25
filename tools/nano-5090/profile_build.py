"""Produce fresh GCC and optional BOLT profiles, then a separate optimized engine."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from build import ROOT, build_cmd, configure, require, run, source_stamp, tool, workspace
from train import train

# Changed C++ units plus the worker and decode path. Dead code in other models may
# legitimately produce a missing-profile warning with GCC partial training.
UNITS = ("elastic_array", "expert_tier_lookup", "expert_tier_plan", "experts", "model", "pool", "pooled_kv", "prompt",
         "protocol", "request_parse", "session", "session_decode", "session_forward", "session_mtp", "session_prompt",
         "session_request_read", "session_state", "slot_window")


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as src:
        for chunk in iter(lambda: src.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True, env=dict(os.environ, LC_ALL="C"))


def check_counters(folder, dump):
    files = sorted(folder.glob("*.gcda"))
    require(files and all(p.is_file() and not p.is_symlink() for p in files), "missing or invalid GCC profiles")
    for unit in UNITS:
        matches = [f for f in files if f.name.endswith(f"#{unit}.cpp.gcda")]
        require(matches, f"no profile for {unit}.cpp")
        data = [output(dump, "-l", p) for p in matches]
        require(all(re.search(r"OBJECT_SUMMARY runs=2\b", text) for text in data),
                f"expected two GCC training sessions for {unit}.cpp")
        require(any("COUNTERS arcs" in line and "all zero" not in line for text in data for line in text.splitlines()),
                f"empty counters for {unit}.cpp")
    return {p.name: digest(p) for p in files}


def cuda_section(exe):
    table = output("readelf", "-SW", exe)
    sections = re.findall(r"\] \.nv_fatbin\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", table)
    require(len(sections) == 1, "expected one CUDA fat binary")
    offset, length = [int(x, 16) for x in sections[0]]
    require(length > 0 and offset + length <= exe.stat().st_size, "truncated CUDA fat binary")
    h = hashlib.sha256()
    with exe.open("rb") as f:
        f.seek(offset)
        while length:
            block = f.read(min(length, 1024**2))
            require(block, "short CUDA section read")
            h.update(block)
            length -= len(block)
    return h.hexdigest()


def tools(opts):
    require(not any(os.environ.get(name) for name in ("GCOV_PREFIX", "GCOV_PREFIX_STRIP", "GCOV_ERROR_FILE")),
            "unset gcov path overrides")
    dump = tool(os.environ.get("GCOV_DUMP", "gcov-dump"), opts.plan)
    tool("readelf", opts.plan)
    if opts.pgo_only:
        return dump, None
    tool("nm", opts.plan)
    bolt = tool("llvm-bolt", opts.plan)
    merge = tool("merge-fdata", opts.plan)
    runtime = opts.bolt_runtime or Path(bolt).resolve().parents[1] / "lib/libbolt_rt_instr.a"
    require(opts.plan or (runtime.is_absolute() and runtime.is_file() and runtime.stat().st_size > 0),
            "provide the absolute path to libbolt_rt_instr.a with --bolt-runtime")
    return dump, (bolt, merge, runtime)


def training(opts, exe, folder, phase):
    require(opts.plan or exe.is_file(), f"missing executable {exe}")
    records = []
    for kv in ("fp8", "int8"):
        if opts.plan:
            print(f"# Synthetic {kv} training for {phase} using {exe.name}")
        else:
            records.append(train(exe, opts.profile, folder / f"{phase}-{kv}", kv))
    return records


def write_skip_list(folder, skip):
    unit = folder / "CMakeFiles/model_mistral5.dir/src/models/mistral5/prompt_mixed_avx512.cpp.o"
    symbols = output("nm", "--defined-only", unit).splitlines()
    names = [s.split()[2] for s in symbols if len(s.split()) == 3 and s.split()[1] in ("T", "t")]
    require(len(names) == 1 and "prompt_pair" in names[0], "cannot identify the mixed dot kernel")
    skip.write_text(names[0] + "\n")


def bolt_pass(opts, llvm, folder, exe, record):
    bolt, merge, runtime = llvm
    profiles = folder / "profiles/bolt"
    merged = folder / "profiles/service.fdata"
    skip = folder / "skip.txt"
    instrumented = folder / "basalt-instrument"
    optimized = folder / "basalt-bolt"
    threads = f"--thread-count={opts.jobs}"
    if not opts.plan:
        require(".rela.text " in output("readelf", "-SW", exe), "missing text relocations")
        write_skip_list(folder, skip)
        profiles.mkdir()
    run(opts, [bolt, exe, threads, "--instrument", f"--skip-funcs-file={skip}", "--conservative-instrumentation",
               f"--instrumentation-file={profiles / 'train.fdata'}", "--instrumentation-file-append-pid",
               f"--runtime-instrumentation-lib={runtime}", f"--instrumentation-binpath={instrumented}",
               "-o", instrumented])
    sessions = training(opts, instrumented, folder, "bolt")
    if opts.plan:
        print(f"# Merge the two per-process profiles with {merge} into {merged}")
    else:
        records = []
        for row in sessions:
            files = [f for f in profiles.glob("train.fdata*") if re.search(rf"(?<!\d){row['pid']}(?!\d)", f.name)]
            require(len(files) == 1 and not files[0].is_symlink() and files[0].is_file(),
                    "missing or ambiguous BOLT process profile")
            records.append(files[0])
        require(len(set(records)) == 2 and set(records) == set(profiles.glob("train.fdata*")),
                "expected two distinct BOLT profiles")
        with merged.open("xb") as dst:
            run(opts, [merge, *records], stdout=dst)
        data = merged.read_bytes()
        require(all(s in data for s in (b"ExpertPool", b"mistral5")) and data.count(b"\n") > 5000,
                "insufficient BOLT profile coverage")
        require(digest(exe) == record["pgo_sha256"], "PGO executable changed after instrumentation")
        record["bolt"] = dict(sessions=sessions, merged_sha256=digest(merged), records=data.count(b"\n"))
    run(opts, [bolt, exe, threads, f"--data={merged}", "--reorder-blocks=ext-tsp", "--reorder-functions=cdsort",
               "--split-functions", "--split-all-cold", "--dyno-stats", "--print-profile-stats", "-o", optimized])
    if not opts.plan:
        require(".note.bolt_info" in output("readelf", "-SW", optimized), "no BOLT metadata")
        require(cuda_section(optimized) == record["cuda_sha256"], "BOLT changed the CUDA image")
        require(os.access(optimized, os.X_OK), "BOLT output is not executable")
        record["bolt_sha256"] = digest(optimized)
        os.link(optimized, ROOT / "bin/basalt-bolt")


def profile(opts, suite, build):
    folder = ROOT / build
    gcc = folder / "profiles/gcc"
    engine = ROOT / "bin/basalt"
    generator = folder / "basalt-generate"
    if not opts.plan:
        require(opts.profile.is_absolute() and opts.profile.is_file(), "pass an absolute path to a Nano pack")
        require(re.fullmatch(r"[/A-Za-z0-9._+-]+", str(ROOT)), "use a simple path without spaces for profile builds")
    dump, llvm = tools(opts)
    gen = configure(opts, suite, build, "generate")
    use = configure(opts, suite, build, "use")
    record = dict(generate=gen, use=use)
    with workspace(opts, build, record):
        if not opts.plan:
            gcc.mkdir(parents=True)
        run(opts, gen)
        run(opts, build_cmd(opts, build, "basalt"))
        if not opts.plan:
            engine.rename(generator)
            record["revision"] = source_stamp(build)
            record["generator_sha256"] = digest(generator)
            record["cuda_sha256"] = cuda_section(generator)
        record["training"] = training(opts, generator, folder, "gcc")
        if not opts.plan:
            record["counters"] = check_counters(gcc, dump)
        run(opts, use)
        run(opts, build_cmd(opts, build, "basalt", "basalt-device", "basalt-vision", "basalt-bench"))
        if not opts.plan:
            require(source_stamp(build) == record["revision"], "source revision changed during PGO")
            require(record["counters"] == {p.name: digest(p) for p in gcc.glob("*.gcda")},
                    "GCC counters changed during profile use")
            require(cuda_section(engine) == record["cuda_sha256"], "CUDA image changed between compiler passes")
            record["pgo_sha256"] = digest(engine)
        if llvm:
            bolt_pass(opts, llvm, folder, engine, record)
        if not opts.plan:
            for session in record["training"] + record.get("bolt", {}).get("sessions", []):
                require(session["commit"] == record["revision"], "training engine revision changed")
            (folder / "profiles.json").write_text(json.dumps(record, indent=2) + "\n")
            print("PGO engine in bin/basalt" + (" and optimized copy in bin/basalt-bolt" if llvm else ""))
