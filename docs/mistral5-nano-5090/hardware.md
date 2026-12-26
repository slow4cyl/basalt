# Nano test hardware and software

[Release guide](../mistral5-nano-5090.md) · [R9 runs](r9-results.md) · [R3 native](upstream.md) · [R3 server](serving.md) · [Build options](build.md)

All new measurements used **one GeForce RTX 5090 at a 600 W power limit**. They describe this machine. Available VRAM, RAM bandwidth, CPU speed and the model pack can all affect expert placement and results.

| Component | Test configuration |
| --- | --- |
| Processor | AMD EPYC 4585PX, 16 Zen 5 cores, 32 threads, 96 + 32 MiB L3, one NUMA node |
| Motherboard | ASUS ROG Crosshair X870E Apex, BIOS 2306 |
| RAM | V-Color 2 × 24 GiB, dual-channel DDR5-8400 |
| Graphics | NVIDIA GeForce RTX 5090, 32 GiB GDDR7, SM 120, PCIe 5.0 ×16 |
| Storage | Intel Optane P5800X 1.6 TB, ext4 |
| OS | CachyOS with a custom `7.4.0-3-cachyos-epyc-nano-bb` kernel, Clang AutoFDO and Propeller |
| CPU policy | SMT enabled, AMD P-State EPP, performance governor, 15 expert workers |
| Toolchain | NVIDIA driver 620.85.02, CUDA 13.5.79, GCC 16.2.1, CMake 3.31.6, Ninja, Release, `120-real` |

## GPU settings

The card was overclocked. These are the configured offsets on the test machine. The software leaves clocks, voltages and power limits alone. Actual clock speeds vary under load. The [R9 native runs](r9-study.json) and [R3 runs](upstream-results.json) include per-task clock samples.

| Domain | Clock offset | Voltage offset |
| --- | ---: | ---: |
| GPC | +264 MHz | −38 mV |
| XBAR | +392 MHz | −12 mV |
| SYS | +392 MHz | −10 mV |
| NVD | +392 MHz | −8 mV |
| Memory | +6,000 MHz in driver units | Unchanged |

## R9 test binaries

The [R9 comparison](r9.md#measurements) used the same profiled R6 executable as below. The R9 native executable at `c5be6658e4` has SHA-256 `2335d072e1e80f421f0f2afc9c2c3954f45c5802f5b251bd5986344458044955`. See [both build records](r9-comparison.json) for the individual compiler profiles and driver digests.

## R6 test binaries

The [R6 comparison](r6.md) uses separate GCC profiles and BOLT training for each build. On the machine above, the executable SHA-256 values were

| Engine | SHA-256 |
| --- | --- |
| R5 `d0a61204ee` | `ff39e6b5b0698f862f37879e78724d6083eafbdb15e0fc91883523baf31219e0` |
| R6 `22a6ff8925` | `52b3aa8786a8c2ff5049939d4d6cc0d89e01cb69badf30bcaca4c628e4964757` |

## R3 build identity

The [matched source comparison](upstream.md) uses the native Zen 5 compiler settings on both checkouts. Neither of those binaries uses profile-guided optimization. The [HTTP comparison](serving.md) also measures the separately optimized server executable. Its [profile recipe](profiles.md) uses GCC PGO followed by LLVM BOLT. The published source contains synthetic training inputs so that another machine can generate its own profiles.

| Executable | SHA-256 |
| --- | --- |
| Upstream native | `e46dd6b0f6bd65ba58ef46f433fd284459053d561236d554804c683dcd21a45f` |
| Christmas native | `5198b58d3e2011b0598449fe865f9750e7ba275bd79f808455dc687813d5826f` |
| Christmas profiled | `532681f94a29ebbf3e2f7949345cf8ac1a2ab4e6145590b504ffbce4343bfc18` |
| R3 Portable, 64K build check | `39c0390b7fbfddb06a601b46ad4097d0be19bb0adf6ef5ef9022c95fecd32801` |
| R3 Zen 5, 64K build check | `d06f99d0e8c4a599f5205835308b8ed8790fbb6524c1ad85bfe9d5cdf8db2ec2` |

The [64K build check](validation.md#64k-build-comparison) used fresh checkouts. Its Zen 5 executable has the same source revision and CMake options as the native Christmas build above, but the executable hashes differ. The published results identify each binary separately.

No custom kernel, overclock, downloaded execution profile or system tuning script is required to build the source. The [historical checks](validation.md) identify their own baselines.
