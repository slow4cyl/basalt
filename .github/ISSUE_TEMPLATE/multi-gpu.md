---
name: Multi-GPU feedback
about: Share what happened with Mistral 5 Nano on two or more GPUs
title: "[Multi-GPU] "
labels: ""
assignees: ""
---

Thanks for trying the Christmas Edition. Only one RTX 5090 has been tested for this release. Both successful runs and failures are useful.

### What worked or failed?

Describe the expected and observed behavior. If possible, include the shortest command that reproduces it.

### Hardware and software

- Fork tag or commit, build mode, OS, driver and CUDA versions
- CPU, RAM and each GPU model, VRAM size, power limit and PCIe link
- Model pack, context, KV type, worker count and expert placement options

### Results

Include the GPU order and split, whether experts spilled to disk, input and output token counts, time to first token, and decode tokens/s if available. Label any single-card reference with its settings.

Please remove prompts, model outputs, API keys, hostnames and private paths from logs.
