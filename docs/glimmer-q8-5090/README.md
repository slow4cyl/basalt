# Muse Glimmer 1.5 30B Q8_0 on Basalt 0.11.0

## What this adds to stock Basalt 0.11.0

<p>This fork runs <a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/tree/77f253e3af7f9099a9083f2f181fd414989bcb8b">Tanju42’s Q8_0 pack</a> unchanged on a single RTX 5090. It adds a <strong>Q8_0 loader</strong>, <strong>Q8 CUDA kernels</strong> and a <strong>RAM-backed global KV cache</strong> for 512K context. <a href="https://github.com/jesdga95/basalt/tree/v0.11.0">Stock 0.11.0</a> supports Glimmer in NVFP4 and MXFP8.</p>

<picture>
  <source media="(max-width: 700px)" srcset="images/banner-phone.png">
  <img src="images/banner-web.png" alt="Muse Glimmer 1.5 30B Q8_0 on Basalt 0.11.0 with 512K text context on a single RTX 5090.">
</picture>

<a href="#start">Setup</a> · <a href="#memory">VRAM</a> · <a href="#performance">Results</a> · <a href="#changes">Code changes</a> · <a href="#system">Test system</a> · <a href="#credits">Credits</a>

<details id="comparison"><summary>Compare Glimmer support with upstream 0.11.0</summary>

<table><thead><tr><th>Feature</th><th>Main at <a href="https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6">14a54d7</a></th><th>This fork</th></tr></thead><tbody>
<tr><td>Model format</td><td>NVFP4 and MXFP8</td><td>Adds Q8_0 conversion, loading and CUDA kernels</td></tr>
<tr><td>Active KV</td><td>On the GPU</td><td>Global KV in RAM with a GPU copy of the prefix. Local windows stay in VRAM</td></tr>
<tr><td>Chat reuse</td><td>Prompt reuse and parked chats</td><td>Adds a checkpoint for late edits and saves only changed global KV after a restore</td></tr>
<tr><td>Drafting and KV</td><td>DFlash2 and INT8 KV</td><td>Uses both with 16 draft positions</td></tr>
</tbody></table>
<p>Performance comparisons use the initial 0.11.0 Q8 port. A direct comparison with stock 0.11.0 would require different weights.</p>

</details>

<a name="start"></a>

## Setup and model download

<p><strong>Tested on</strong> one RTX 5090 with 32 GiB VRAM, 48 GiB system RAM and Linux. The 512K profile runs one text session at a time.</p>
<p><strong>Engine</strong> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/basalt-v0.11.0-glimmer-q8-r3-kit.tar.gz"><strong>Download the R3 source kit</strong></a> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/basalt-v0.11.0-glimmer-q8-r3-kit.tar.gz.sha256">SHA-256</a> · <a href="https://github.com/slow4cyl/basalt/tree/v0.11.0-glimmer-q8-5090.3">Browse source</a> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/glimmer-128k.json">128K profile</a> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/glimmer-512k.json">512K profile</a></p>
<p><a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/resolve/77f253e3af7f9099a9083f2f181fd414989bcb8b/Muse-Glimmer-1.5-30B-Q8_0.basalt?download=true">Download Q8_0 model (33.23 GB)</a> · <a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/resolve/77f253e3af7f9099a9083f2f181fd414989bcb8b/Muse-Glimmer-1.5-30B-Q8_0.basalt.sha256">SHA-256 file</a> · <a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/tree/77f253e3af7f9099a9083f2f181fd414989bcb8b">Pack files</a></p>
<p>The pack includes the DFlash2 assistant, chat template and vision component. Vision stays off in this profile.</p>

<details id="quick"><summary>Build the fork and start a local 512K session</summary>

<p>Download the <strong>R3 source kit</strong> and its SHA-256 file above. The kit includes the production engine source, build script, both profiles and measurements. GitHub’s automatic source archives omit the build kit. Download the weights separately.</p>
<p>This build targets <strong>Zen 5 and SM 120</strong> on Linux x86-64 with CUDA 13.5, GCC 16, CMake, Ninja and uv. Use a fresh directory. The rebuild script checks all files before extracting the source, so leave the kit unchanged.</p>

~~~bash
sha256sum --check basalt-v0.11.0-glimmer-q8-r3-kit.tar.gz.sha256 || exit 1
tar -xzf basalt-v0.11.0-glimmer-q8-r3-kit.tar.gz
cd basalt-v0.11.0-glimmer-q8-r3-kit
bash rebuild.sh
src=basalt-v0.11.0-glimmer-q8-r3
(cd "$src" && uv sync --frozen --no-dev)
cp glimmer-512k.json glimmer-local.json
~~~

<p>Put the model and its checksum together in the working directory. Verify the pack and stop if verification fails.</p>

~~~bash
sha256sum --check Muse-Glimmer-1.5-30B-Q8_0.basalt.sha256
~~~

<p>Set <code>models[0].model</code> in <code>glimmer-local.json</code> to the full path of the verified model. Start the server in the same shell.</p>

~~~bash
export BASALT_Q8_PREFILL=int8
"$src/bin/basalt" config check "$PWD/glimmer-local.json"
"$src/bin/basalt" serve --config "$PWD/glimmer-local.json"
~~~

<p>Check <code>http://127.0.0.1:19187/health</code> for <code>loaded</code>. The production source rebuild and HTTP checks ran in a container. The kit finds compilers on PATH and omits the local runtime library path. See BUILD.md for overrides.</p>

</details>

<details id="runtime"><summary>Context, sampling and chat settings</summary>

<table><tbody><tr><td>Execution</td><td>GPU 0 · one active request · KV pool on · alias <code>glimmer</code></td></tr>
<tr><td>Context</td><td>524,288 positions shared by the template, prompt, tools, reasoning and answer</td></tr>
<tr><td>Prompt processing</td><td>INT8 · vision off · optional BF16 projection and BF16 prompt modes</td></tr>
<tr><td>Speculation</td><td>DFlash2 · <code>--spec 16</code></td></tr>
<tr><td>Cache</td><td>INT8 KV · <code>--kv-resident host</code> · GPU prefix sized to available memory. The 131,072-token profile can keep KV on the card</td></tr>
<tr><td>Reserves</td><td>1,024 MiB VRAM · 4,096 MiB system RAM</td></tr>
<tr><td>Parked chats</td><td>Four slots · 8,192 MiB shared · 8,192 MiB minimum free RAM</td></tr>
<tr><td>Sampling</td><td>Temperature 1.0 · top-p 0.95 · top-k 64 · min-p 0</td></tr>
<tr><td>Penalties</td><td>Repetition 1.0 · presence 0 · frequency 0</td></tr>
<tr><td>Reasoning</td><td><code>xhigh</code> · automatic reply fitting off by default</td></tr></tbody></table>
<p>Leave room for the answer. A 65,536-token reply fits alongside up to 458,744 input positions, including formatting and tools. The server reserves eight additional positions. The long-tool tests used a 516,096 limit with reply fitting enabled.</p>
<p>The test profile binds to loopback. Replace the model path in a local copy.</p>

<details><summary>Show glimmer-512k.json</summary>

~~~json
{
  "version": 2,
  "models": [
    {
      "alias": "glimmer",
      "model": "/models/Muse-Glimmer-1.5-30B-Q8_0.basalt",
      "gpu": "0",
      "max-running": 1,
      "kv-pool": "on",
      "kv": "int8",
      "max-context": 524288,
      "spec": 16,
      "vision": "off",
      "vram-reserve-mib": 1024,
      "ram-reserve-mib": 4096,
      "temperature": 1.0,
      "top-p": 0.95,
      "top-k": 64,
      "min-p": 0,
      "repetition-penalty": 1.0,
      "presence-penalty": 0,
      "frequency-penalty": 0,
      "reasoning-effort": "xhigh",
      "kv-resident": "host",
      "conversation-cache-mib": 8192,
      "conversation-cache-slots": 4,
      "conversation-cache-min-free-mib": 8192
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 19187
  }
}
~~~

</details>

</details>

<details id="identity"><summary>Model provenance, file size and checksum</summary>

<table><tbody>
<tr><td>Model</td><td>Meta Muse Glimmer 1.5 30B · Q8_0 · stock text weights</td></tr>
<tr><td>Pack</td><td><a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/resolve/77f253e3af7f9099a9083f2f181fd414989bcb8b/Muse-Glimmer-1.5-30B-Q8_0.basalt?download=true">Muse-Glimmer-1.5-30B-Q8_0.basalt</a> · 33,230,624,245 bytes</td></tr>
<tr><td>Revision</td><td><a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/tree/77f253e3af7f9099a9083f2f181fd414989bcb8b"><code>77f253e3af7f9099a9083f2f181fd414989bcb8b</code></a></td></tr>
<tr><td>SHA-256</td><td><code>27b488dc053840fed2bd23186cae90f9061a7daac6c246c9537eab13dea0681a</code></td></tr>
<tr><td>Text</td><td><a href="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-Q8_0.gguf">Unsloth Q8_0 GGUF</a> · 731 source tensors</td></tr>
<tr><td>Assistant</td><td><a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/blob/29586efd3008f8df8f0c6fd573ec283e3cd85e43/model.safetensors">Meta DFlash2</a> · 153 source tensors</td></tr>
<tr><td>Other components</td><td><a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/model-00005-of-00005.safetensors">Vision shard</a> · <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja">Meta chat template</a></td></tr>
</tbody></table><p>Reconstructing the source files from the pack reproduced the published Q8, assistant and vision hashes. This verifies the component files against the published revisions.</p>

</details>

<a name="memory"></a>

## How much context stays in VRAM?

<p>During generation, the GPU can hold a copy of the first <strong>220K tokens</strong>. Around 292K, the transfer buffers need more space. The GPU then keeps the first <strong>184K tokens</strong> through the 512K limit.</p>

<picture>
  <source media="(max-width: 700px)" srcset="images/vram-phone.png">
  <img src="images/vram-web.png" alt="Global KV on the RTX 5090 reaches 220K tokens, falls to 184K near 292K and stays there until 512K. At capacity, 35.9% is mirrored on the GPU and 328K tokens are in RAM only.">
</picture>

<details id="placement"><summary>Exact cache sizes and memory placement</summary>

<p>On this system Basalt dedicated <strong>884 MiB</strong> to 131,072 positions. It temporarily reuses idle prompt and transfer buffers for additional entries during generation. The dedicated 128K is included in both totals.</p>
<table><thead><tr><th>GPU prefix</th><th>Positions</th><th>Global KV</th></tr></thead>
<tbody><tr><td>Dedicated</td><td>131,072</td><td>884 MiB</td></tr>
<tr><td>Extended</td><td>225,280</td><td>1,519 MiB</td></tr>
<tr><td>Near capacity</td><td>188,416</td><td>1,271 MiB</td></tr></tbody></table>
<p>With the 524,288-token setting, the extended layout leaves room for the 16-row verification window before position 299,008. Near capacity, the GPU mirrors 35.9% of the global history. The sliding-window layers stay on the card separately. Less free VRAM can shrink the prefix.</p>

<h4>RTX 5090 &nbsp; / &nbsp; 32 GiB</h4>
<b>27.78 GiB of model weights</b><p>Projection matrices and the output head stay on the GPU. Local attention, working buffers and a reusable copy of the start of the conversation share the remaining space.</p>

<h4>DDR5-8400 &nbsp; / &nbsp; 48 GiB</h4>
<b>Up to 3.45 GiB of global KV</b><p>System RAM also holds the 1.33 GiB token embedding, the selector tables and up to 8 GiB of parked chats. The Optane drive stores the model file.</p>

<p>One conversation generates at a time. Switch chats using a stable session ID for each one. Up to four parked chats share the RAM budget. Long histories can fill that budget before all four slots are used.</p>

</details>

<a name="performance"></a>

## Results on one RTX 5090

<p>Revision 3 · 22 Dec 2026 CT · measured tree <code>24bdfc23f1</code> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/context.csv">Context CSV</a> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/results.json">Results JSON</a></p>
<p>These local runs used the unchanged Q8_0 pack. They are separate from Basalt’s community leaderboard. The comparisons here use the first Q8 port of 0.11.0 as their baseline.</p>

<picture>
  <source media="(max-width: 700px)" srcset="images/speed-phone.png">
  <img src="images/speed-web.png" alt="Basalt v0.11.0 revision 3 on one RTX 5090 with Glimmer Q8_0, short prompts. Output in tokens per second was 210.0 for conversation, 158.9 for prose, 719.6 for structured.">
</picture>

<picture>
  <source media="(max-width: 700px)" srcset="images/context-phone.png">
  <img src="images/context-web.png" alt="Basalt v0.11.0 R3, RTX 5090. From 1K to 511K input tokens, conversation went from 220.2 to 76.5 tok/s and prose from 215.3 to 71.6 tok/s. One 512-token sample per task at each of 11 lengths with xhigh reasoning. Minimum free VRAM was 1,129 MiB. The final input left 1,024 positions.">
</picture>

<details id="context-data"><summary>Exact token counts and test method</summary>

<p>One engine session with xhigh reasoning ran a conversation task and a prose task at each input length. The same two requests followed progressively longer reference text. Each task used a fixed seed, 193 for conversation and 241 for prose. We excluded warmup. Across the 22 replies, the engine generated 11,264 tokens. Minimum sampled free VRAM was 1,129 MiB.</p>

<table><thead><tr><th>Length</th><th>Input tokens</th><th>Chat tok/s</th><th>Prose tok/s</th></tr></thead><tbody><tr><td>1K</td><td>1,024</td><td>220.2</td><td>215.3</td></tr>
<tr><td>8K</td><td>8,192</td><td>212.7</td><td>175.4</td></tr>
<tr><td>32K</td><td>32,768</td><td>203.2</td><td>167.6</td></tr>
<tr><td>64K</td><td>65,536</td><td>176.2</td><td>185.7</td></tr>
<tr><td>128K</td><td>131,072</td><td>175.2</td><td>160.2</td></tr>
<tr><td>192K</td><td>196,608</td><td>154.3</td><td>124.0</td></tr>
<tr><td>256K</td><td>262,144</td><td>132.8</td><td>113.2</td></tr>
<tr><td>320K</td><td>327,680</td><td>133.8</td><td>112.3</td></tr>
<tr><td>384K</td><td>393,216</td><td>123.8</td><td>92.0</td></tr>
<tr><td>448K</td><td>458,752</td><td>95.2</td><td>85.8</td></tr>
<tr><td>511K</td><td>523,264</td><td>76.5</td><td>71.6</td></tr></tbody></table>

<p>These 22 samples used a 524,288-token limit and allowed prompt reuse. Input length counts the entire prompt, including reused history. Speed divides generated tokens by generation time only. The short-prompt panel used different inputs and output lengths with the prompt cache disabled. The separate tool session used different requests.</p>

</details>

<h3>Prompt processing</h3><p>Revision 3 saved <strong>466 ms</strong> across four uncached documents of 8,179 to 63,913 tokens. The longer tool test measured a separate 451,893-token first read and a 51,545-token append.</p>

<picture>
  <source media="(max-width: 700px)" srcset="images/prefill-phone.png">
  <img src="images/prefill-web.png" alt="Basalt v0.11.0 Q8 first port vs revision 3. Time reading four documents fell from 19.227 to 18.761 s. Initial tool read and append fell from 172.488 to 170.952 s.">
</picture>

<h3>Tool calls and edits near 504,000 tokens</h3>

<picture>
  <source media="(max-width: 700px)" srcset="images/savings-phone.png">
  <img src="images/savings-web.png" alt="Basalt 0.11.0 Q8 initial port vs R3. Six tool turns took 179.344 vs 177.805 seconds, saving 1.54 seconds or 0.86%. The first request and append accounted for nearly all of the difference.">
</picture>

<p>Five turns in the long tool session averaged <strong>181.4 tok/s</strong> during generation. Reading the initial prompt took most of the time. A later edit reused <strong>502,411</strong> of 504,112 tokens.</p>

<table><thead><tr><th>Request</th><th>New tokens</th><th>Read time</th><th>Total time</th></tr></thead><tbody>
<tr><td>First read</td><td>451,893</td><td>144.37 s</td><td>145.26 s</td></tr>
<tr><td>Append tool output</td><td>51,545</td><td>26.58 s</td><td>27.32 s</td></tr>
<tr><td>Three follow-ups</td><td>171</td><td>0.47 s</td><td>3.27 s</td></tr>
<tr><td>Edit tool output</td><td>1,701</td><td>1.40 s</td><td>1.95 s</td></tr>
<tr><td>Reopen edited chat</td><td>51</td><td>0.38 s</td><td>1.50 s</td></tr>
<tr><td>Reopen original chat</td><td>55</td><td>0.30 s</td><td>1.35 s</td></tr>
</tbody></table>

<p>The table shows selected requests from one nine-turn session per build. We used a 516,096-token limit to exercise automatic reply fitting. Three questions are grouped together. The two restored chats fall outside the six-turn total.</p>

<details id="long"><summary>How we measured speed and draft acceptance</summary>

<p>Short prompts ran once per workload at a 524,288-token limit. The engine generated 896 tokens in conversation, 1,024 in prose and 640 in structured output.</p>
<p>At 503,436–504,112 input tokens, the append, three follow-ups and correction produced 693 tokens in 3.820 seconds of generation. Their total time was 32.54 seconds. The verifier accepted 608 of 1,294 draft tokens (47.0%). The three follow-ups alone generated 524 tokens and accepted 464 of 914 drafts (50.8%).</p>

</details>

<details><summary>Output checks and limitations</summary>

<table><thead><tr><th>Check</th><th>0.11.0 validation</th></tr></thead><tbody>
<tr><td>Forced logits</td><td>1,496 / 1,496 FP32 rows identical to the initial 0.11.0 Q8 port · mean and maximum KL divergence 0</td></tr>
<tr><td>Short generation</td><td>2,560 / 2,560 sampled token IDs matched</td></tr>
<tr><td>Long tool session</td><td>9 / 9 answers matched the initial 0.11.0 port across tool calls, edits and restored chats. Tool identifiers varied.</td></tr>
<tr><td>Editing near capacity</td><td>621,478,996 bytes of saved state and logits matched the initial 0.11.0 Q8 port through position 522,199.</td></tr>
<tr><td>Chat and tools</td><td>5 / 5 turns passed with host KV at 524,288 and 5 / 5 with on-card KV at 131,072. Both profiles passed the tool call check.</td></tr>
<tr><td>Interrupted prompts</td><td>All 256 continuation tokens matched in each of three resume cases.</td></tr>
<tr><td>Source rebuild</td><td>All 1,345 CUDA code sections matched the installed binary. The complete executables have different hashes.</td></tr>
</tbody></table>
<p>The logit check compares two builds using the same Q8_0 weights. It does not measure the quality difference from BF16. The 512K profile was tested with one active text session.</p>

</details>

<details id="history"><summary>Short-prompt comparison with the first 0.11.0 Q8 port</summary>

<h3>The first 0.11.0 Q8 port and revision 3</h3>
<p>Both short runs used the same model, prompt IDs, sampling settings and hardware. Generation speed changed by less than 0.1% in each workload.</p>
<table><thead><tr><th>Workload</th><th>Initial 0.11.0 port</th><th>Revision 3</th></tr></thead><tbody><tr><td>Conversation</td><td>210.06 tok/s</td><td>210.00 tok/s</td></tr>
<tr><td>Prose</td><td>158.79 tok/s</td><td>158.89 tok/s</td></tr>
<tr><td>Structured</td><td>719.26 tok/s</td><td>719.59 tok/s</td></tr></tbody></table>

</details>

<a name="changes"></a>

## Engine and CUDA changes

<p>Revision 3 changes <strong>86 files</strong> from <a href="https://github.com/jesdga95/basalt/releases/tag/v0.11.0">Basalt 0.11.0</a>. The port keeps the native MXFP8 path separate.</p>

<details><summary>CUDA kernels and Q8 weight layout</summary>

<h3>Q8 reads during generation</h3><p>The GPU stores the scales for aligned Q8 projections in column order. Prompt processing and generation read the same layout. This removes two temporary transpose buffers. Tensor Memory Accelerator copies feed the small matrix multiplies used during speculative verification.</p>

<h3>Prompt processing in revision 3</h3>
<ul><li>For eligible Q8 spans of 961–1,024 rows, the scheduler divides the last group of 128×128 tiles into 64×64 tiles so more GPU cores can finish the work in parallel. The smaller kernel transfers scales and values with the Tensor Memory Accelerator.</li>
<li>Paired gate and up projections apply SwiGLU and pack the next Q8 input directly. The kernel preserves the BF16 rounding step in registers and reuses temporary storage.</li></ul>
<h3>Attention and verification</h3>
<ul><li>An 8-bit weight and activation kernel processes prompts. GGUF packs use a 1,024-row grid, with a 1,020-row attention schedule on eligible Q8 spans. Native packs retain their 2,048-row grid.</li>
<li>Short additions use separate warps for scoring, softmax and values through 170 rows. The latter two share a warp through 340 rows. The softmax path also skips unnecessary rescaling through 680 rows.</li>
<li>Verification shares attention reads across rows. Vectorized INT8 value loads preserve the order of floating-point accumulation.</li>
<li>Aligned head storage and padded rows support the output projection without changing the vocabulary.</li>
<li>The DFlash2 assistant uses a short-window NVFP4 kernel for the gate and up projections. The target model stays in Q8_0.</li></ul>

</details>

<details><summary>Basalt loader, memory placement and prompt reuse</summary>

<ul><li>The loader checks Q8 tensor types and dimensions. The converter now passes the checkpoint argument required by the 0.11.0 vision helper. The bundled assistant proposes tokens and the target verifies them.</li>
<li>Token embeddings and selector tables use pinned host memory. The GPU retains an adaptive copy of earlier KV entries and reuses idle temporary storage when possible.</li>
<li>Host allocations account for rounded mapping sizes and free memory. Growth, rollback and restoration each check that the cached positions still refer to the correct history.</li>
<li>Checkpointing avoids replaying long unchanged prefixes after edits. The server can save only changed global KV when parking a restored chat again.</li>
<li>Session switching preserves tool responses and reasoning history. Clients should send the complete conversation with a consistent session ID.</li></ul>

</details>

<details id="files"><summary>File-by-file changes from upstream 0.11.0</summary>

<p>The tested tree is based on <a href="https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6">14a54d7</a>. Revision 3 uses source tree <code>24bdfc23f13c66a60b4d0348f1601e79b952a92e</code>. The <a href="https://github.com/slow4cyl/basalt/commit/87a9091027c92f4f030ce60f9ab50a3cad9b4354">published patch</a> adds 6,677 lines and removes 613, including tests. The only source change during packaging removes a local library path from the optional offline Q6_K converter. All inference and serving files match the tested tree. <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/glimmer-q8-r3.patch">Download patch</a> · <a href="https://github.com/slow4cyl/basalt/releases/download/v0.11.0-glimmer-q8-5090.3/source.json">Source hashes</a></p>

<table><thead><tr><th>File in the patch</th><th>Added</th><th>Removed</th></tr></thead><tbody><tr><td><code>data/flags.toml</code></td><td>+3</td><td>−3</td></tr>
<tr><td><code>docs/configuration/basalt_config.schema.json</code></td><td>+1</td><td>−1</td></tr>
<tr><td><code>docs/configuration/gpus.md</code></td><td>+1</td><td>−1</td></tr>
<tr><td><code>docs/configuration/index.md</code></td><td>+1</td><td>−1</td></tr>
<tr><td><code>include/basalt/core/elastic_array.hpp</code></td><td>+6</td><td>−2</td></tr>
<tr><td><code>include/basalt/core/pooled_kv.hpp</code></td><td>+6</td><td>−3</td></tr>
<tr><td><code>include/basalt/core/vmm.hpp</code></td><td>+4</td><td>−1</td></tr>
<tr><td><code>include/basalt/kernels/dense_ops.hpp</code></td><td>+3</td><td>−1</td></tr>
<tr><td><code>include/basalt/kernels/native_mmvq.hpp</code></td><td>+3</td><td>−0</td></tr>
<tr><td><code>include/basalt/kernels/window_gemm.hpp</code></td><td>+9</td><td>−0</td></tr>
<tr><td><code>include/basalt/model/adapter.hpp</code></td><td>+3</td><td>−0</td></tr>
<tr><td><code>include/basalt/model/flag_defaults.hpp</code></td><td>+0</td><td>−1</td></tr>
<tr><td><code>include/basalt/model/flag_table.inc</code></td><td>+2</td><td>−2</td></tr>
<tr><td><code>include/basalt/models/museglimmer/kernels.hpp</code></td><td>+38</td><td>−0</td></tr>
<tr><td><code>include/basalt/prefill/q8_gemm.hpp</code></td><td>+26</td><td>−2</td></tr>
<tr><td><code>include/basalt/program/options.hpp</code></td><td>+4</td><td>−3</td></tr>
<tr><td><code>serve/api/responses.py</code></td><td>+6</td><td>−4</td></tr>
<tr><td><code>serve/frontend.py</code></td><td>+29</td><td>−5</td></tr>
<tr><td><code>serve/handler_chat.py</code></td><td>+5</td><td>−2</td></tr>
<tr><td><code>serve/handler_raw.py</code></td><td>+3</td><td>−1</td></tr>
<tr><td><code>serve/models/__init__.py</code></td><td>+2</td><td>−1</td></tr>
<tr><td><code>serve/models/museglimmer.py</code></td><td>+3</td><td>−3</td></tr>
<tr><td><code>serve/tests/test_config.py</code></td><td>+1</td><td>−1</td></tr>
<tr><td><code>serve/tests/test_museglimmer_template.py</code></td><td>+54</td><td>−0</td></tr>
<tr><td><code>src/core/elastic_array.cpp</code></td><td>+12</td><td>−8</td></tr>
<tr><td><code>src/core/pooled_kv.cpp</code></td><td>+46</td><td>−12</td></tr>
<tr><td><code>src/core/vmm.cpp</code></td><td>+34</td><td>−0</td></tr>
<tr><td><code>src/kernels/cuda/dense_ops_candidates.cuh</code></td><td>+19</td><td>−2</td></tr>
<tr><td><code>src/kernels/cuda/dense_ops_candidates_entry.cuh</code></td><td>+13</td><td>−3</td></tr>
<tr><td><code>src/kernels/cuda/native_mmvq.cu</code></td><td>+12</td><td>−0</td></tr>
<tr><td><code>src/kernels/cuda/native_mmvq_single.cuh</code></td><td>+18</td><td>−0</td></tr>
<tr><td><code>src/kernels/cuda/window_gemm.cu</code></td><td>+51</td><td>−9</td></tr>
<tr><td><code>src/kernels/cuda/window_gemm.cuh</code></td><td>+33</td><td>−14</td></tr>
<tr><td><code>src/kernels/cuda/window_gemm_f8.cu</code></td><td>+23</td><td>−0</td></tr>
<tr><td><code>src/kernels/cuda/window_gemm_kernels.hpp</code></td><td>+7</td><td>−4</td></tr>
<tr><td><code>src/kernels/cuda/window_gemm_nvfp4.cu</code></td><td>+10</td><td>−4</td></tr>
<tr><td><code>src/models/museglimmer/adapter.cpp</code></td><td>+6</td><td>−0</td></tr>
<tr><td><code>src/models/museglimmer/batch_draft.cpp</code></td><td>+28</td><td>−1</td></tr>
<tr><td><code>src/models/museglimmer/drafter.cpp</code></td><td>+9</td><td>−8</td></tr>
<tr><td><code>src/models/museglimmer/drafter.hpp</code></td><td>+8</td><td>−0</td></tr>
<tr><td><code>src/models/museglimmer/drafter_load.cpp</code></td><td>+25</td><td>−12</td></tr>
<tr><td><code>src/models/museglimmer/kernels/attn.cu</code></td><td>+87</td><td>−11</td></tr>
<tr><td><code>src/models/museglimmer/kernels/attn_mma.cu</code></td><td>+142</td><td>−33</td></tr>
<tr><td><code>src/models/museglimmer/kernels/attn_prompt.cu</code></td><td>+369</td><td>−100</td></tr>
<tr><td><code>src/models/museglimmer/kernels/glue.cu</code></td><td>+68</td><td>−3</td></tr>
<tr><td><code>src/models/museglimmer/model.cpp</code></td><td>+508</td><td>−54</td></tr>
<tr><td><code>src/models/museglimmer/model.hpp</code></td><td>+82</td><td>−14</td></tr>
<tr><td><code>src/models/museglimmer/museglimmer.cmake</code></td><td>+16</td><td>−1</td></tr>
<tr><td><code>src/models/museglimmer/pack.cpp</code></td><td>+7</td><td>−0</td></tr>
<tr><td><code>src/models/museglimmer/pack.hpp</code></td><td>+6</td><td>−2</td></tr>
<tr><td><code>src/models/museglimmer/prompt.cpp</code></td><td>+460</td><td>−40</td></tr>
<tr><td><code>src/models/museglimmer/prompt.hpp</code></td><td>+59</td><td>−15</td></tr>
<tr><td><code>src/models/museglimmer/session.cpp</code></td><td>+183</td><td>−19</td></tr>
<tr><td><code>src/models/museglimmer/session_decode.cpp</code></td><td>+43</td><td>−4</td></tr>
<tr><td><code>src/models/museglimmer/session_forward.cpp</code></td><td>+381</td><td>−44</td></tr>
<tr><td><code>src/models/museglimmer/session_internal.hpp</code></td><td>+109</td><td>−9</td></tr>
<tr><td><code>src/models/museglimmer/session_prompt.cpp</code></td><td>+52</td><td>−7</td></tr>
<tr><td><code>src/models/museglimmer/session_state.cpp</code></td><td>+97</td><td>−19</td></tr>
<tr><td><code>src/models/museglimmer/split.cpp</code></td><td>+47</td><td>−22</td></tr>
<tr><td><code>src/models/museglimmer/split.hpp</code></td><td>+1</td><td>−1</td></tr>
<tr><td><code>src/models/museglimmer/split_forward.cpp</code></td><td>+14</td><td>−8</td></tr>
<tr><td><code>src/models/museglimmer/split_test.cpp</code></td><td>+18</td><td>−0</td></tr>
<tr><td><code>src/prefill/q8_gemm.cu</code></td><td>+231</td><td>−74</td></tr>
<tr><td><code>src/program/cli/arguments.cpp</code></td><td>+22</td><td>−1</td></tr>
<tr><td><code>src/program/cli/flag_help.inc</code></td><td>+4</td><td>−2</td></tr>
<tr><td><code>src/program/generate/adapter.cpp</code></td><td>+1</td><td>−0</td></tr>
<tr><td><code>src/program/serve/prompt_parts.hpp</code></td><td>+9</td><td>−0</td></tr>
<tr><td><code>src/program/serve/session_request_read.cpp</code></td><td>+12</td><td>−0</td></tr>
<tr><td><code>src/program/serve/session_write.cpp</code></td><td>+8</td><td>−1</td></tr>
<tr><td><code>tests/kernels/dense_ops_parity.cpp</code></td><td>+12</td><td>−4</td></tr>
<tr><td><code>tests/kernels/q8_gemm_test.cpp</code></td><td>+19</td><td>−2</td></tr>
<tr><td><code>tests/kernels/window_gemm_parity.cpp</code></td><td>+205</td><td>−1</td></tr>
<tr><td><code>tests/models/museglimmer/attn_w4a4_test.cpp</code></td><td>+4</td><td>−0</td></tr>
<tr><td><code>tests/models/museglimmer/glue_parity.cu</code></td><td>+98</td><td>−1</td></tr>
<tr><td><code>tests/models/museglimmer/kv_nvfp4_parity.cu</code></td><td>+11</td><td>−0</td></tr>
<tr><td><code>tests/models/museglimmer/kv_state_test.cpp</code></td><td>+19</td><td>−2</td></tr>
<tr><td><code>tests/models/museglimmer/q6k_parity.cu</code></td><td>+210</td><td>−0</td></tr>
<tr><td><code>tests/models/museglimmer/q8_prefill_parity.cu</code></td><td>+211</td><td>−0</td></tr>
<tr><td><code>tests/models/museglimmer/skip_resume_test.cpp</code></td><td>+214</td><td>−0</td></tr>
<tr><td><code>tests/program/prompt_parts_test.cpp</code></td><td>+12</td><td>−0</td></tr>
<tr><td><code>tools/convert/checkpoint_museglimmer.py</code></td><td>+10</td><td>−2</td></tr>
<tr><td><code>tools/convert/convert.py</code></td><td>+69</td><td>−2</td></tr>
<tr><td><code>tools/convert/ggml_requant.py</code></td><td>+85</td><td>−0</td></tr>
<tr><td><code>tools/convert/gguf_museglimmer.py</code></td><td>+657</td><td>−0</td></tr>
<tr><td><code>tools/convert/test_gguf_museglimmer.py</code></td><td>+713</td><td>−0</td></tr>
<tr><td><code>tools/convert/verify_gguf_museglimmer.py</code></td><td>+525</td><td>−0</td></tr></tbody></table>

</details>

<a name="system"></a>

## Test system

<p>AMD EPYC 4585PX · 48 GiB DDR5-8400 · RTX 5090 32 GiB · CachyOS</p>

<details><summary>Hardware, firmware and build settings</summary>

<table><tbody>
<tr><td>CPU</td><td>AMD EPYC 4585PX · Zen 5 · 16 cores, 32 threads · 96 + 32 MiB L3 · 1 NUMA node</td></tr>
<tr><td>Motherboard</td><td>ASUS ROG Crosshair X870E Apex · BIOS 2306</td></tr>
<tr><td>RAM</td><td>V-Color 2 × 24 GiB · single rank · dual-channel DDR5-8400</td></tr>
<tr><td>GPU</td><td>NVIDIA GeForce RTX 5090 · 32 GiB GDDR7 · SM 120 · PCIe 5.0 ×16 · 600 W limit</td></tr>
<tr><td>Storage</td><td>Intel Optane P5800X 1.6 TB · ext4</td></tr>
<tr><td>Host</td><td>CachyOS · <code>7.3.10-1-cachyos-epyc</code> · NVIDIA open 620.85.02</td></tr>
<tr><td>Compiler</td><td>GCC 16 · CUDA 13.5 · CMake · Ninja · <code>120-real</code></td></tr>
<tr><td>Reference CPU build</td><td><code>-march=znver5</code> · <code>-mtune=znver5</code> · <code>-O3</code> · 512-bit vector preference · LTO · PGO, BOLT and CUDA fast math off</td></tr>
</tbody></table>

</details>

<details><summary>GPU clocks, voltage offsets and temperature</summary>

<p>These are the settings used on the test card. The offsets describe the configured requests. Actual frequencies vary under load.</p>
<table><thead><tr><th>Clock domain</th><th>Clock offset</th><th>Voltage offset</th></tr></thead><tbody>
<tr><td>GPC</td><td>+247 MHz</td><td>−38 mV</td></tr>
<tr><td>XBAR</td><td>+392 MHz</td><td>−12 mV</td></tr>
<tr><td>SYS</td><td>+392 MHz</td><td>−10 mV</td></tr>
<tr><td>Memory</td><td>+6,000 MHz¹</td><td>Unchanged</td></tr>
</tbody></table><p>¹ Memory offset in driver units. Across 1,181 samples at ≥90% GPU utilization in the long-tool run, the reported SM clock ranged from 2,310 to 3,187 MHz with a median of 2,752 MHz. Memory reported 16,801 MHz. Peak sampled board power was 566.3 W and peak GPU temperature was 69.0 °C. Across all 1,264 samples, peak VRAM usage was 31,024 MiB and minimum free VRAM was 1,145 MiB.</p>

</details>

<details><summary>Linux kernel, scheduler and NVIDIA driver</summary>

<ul><li><a href="https://github.com/CachyOS/linux/releases/tag/cachyos-7.3.9-1">CachyOS 7.3.9-1</a> with the <a href="https://cdn.kernel.org/pub/linux/kernel/v7.x/ChangeLog-7.3.10">7.3.10 stable update</a> and EPYC-specific scheduler changes.</li>
<li>The scheduler checks current concurrency before rejecting a cache domain. Initial placement accounts for the different L3 capacities of the two CPU chiplets. Active groups keep their current cache domain.</li>
<li>AMD P-State EPP with the performance governor and SMT enabled. The kernel keeps the heterogeneous memory dependencies needed by the GPU driver.</li>
<li><a href="https://github.com/NVIDIA/open-gpu-kernel-modules/releases/tag/620.85.02">NVIDIA open 620.85.02</a> includes the <a href="https://github.com/CachyOS/kernel-patches/commit/3fb94332113005a051a58b3e0e03700e088ae128">CachyOS DMA mapping fix</a>.</li></ul>
<p>This is the host configuration for the measurements. The effect of the kernel changes on inference speed was not measured separately.</p>

</details>

<a name="credits"></a>

## Credits and sources

<p><strong>Basalt</strong> · Thanks to Jesús Gulfo and the <a href="https://github.com/jesdga95/basalt/graphs/contributors">Basalt contributors</a>. This fork builds on their Glimmer engine, DFlash2 support and chat cache.</p>
<p><strong>Model and conversion</strong> · <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B">Meta</a> released the model, <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/blob/29586efd3008f8df8f0c6fd573ec283e3cd85e43/model.safetensors">assistant</a> and <a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja">chat template</a>. <a href="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-Q8_0.gguf">Unsloth</a> produced the Q8_0 GGUF. <a href="https://github.com/Tanju42/basalt/tree/fcb5e78b164eff0534a526d12c6a3d3ee1888d4e">Tanju42</a> provided the converter, loader and Q8 decode work, and published the <a href="https://huggingface.co/Tanju42/Muse-Glimmer-1.5-30B-Basalt/tree/77f253e3af7f9099a9083f2f181fd414989bcb8b">Basalt pack</a>.</p>
<h3>Code adapted for this fork</h3>
<ul>
<li><a href="https://github.com/jesdga95/basalt/pull/3996">bmitch87 #3996</a> added host-backed global KV for Glimmer. <a href="https://github.com/jesdga95/basalt/pull/3687">ParachutePeople #3687</a> skipped prompt computations whose outputs go unused.</li>
<li><strong>woodsonl</strong> optimized <a href="https://github.com/jesdga95/basalt/pull/3796">row reduction</a>, <a href="https://github.com/jesdga95/basalt/pull/3802">logit softcapping</a> and <a href="https://github.com/jesdga95/basalt/pull/3805">KV preparation</a>.</li>
<li><a href="https://github.com/jesdga95/basalt/pull/4125">giveen #4125</a> fixed padded Q8 activation scales. <a href="https://github.com/jesdga95/basalt/pull/4140">jemo19 #4140</a> optimized short NVFP4 SwiGLU windows used by the assistant.</li>
</ul>
<h3>Upstream work and design influences</h3>
<ul>
<li>Upstream Q8 prompt kernels include tjm8874’s <a href="https://github.com/jesdga95/basalt/pull/575">two-block TMA kernel</a> and <a href="https://github.com/jesdga95/basalt/pull/657">128×128 GEMM</a>, plus <a href="https://github.com/jesdga95/basalt/pull/3354">fritskarl’s persistent GEMM</a>.</li>
<li>Upstream KV staging combines <a href="https://github.com/jesdga95/basalt/pull/3694">bjh1004’s implementation</a> with <a href="https://github.com/jesdga95/basalt/pull/3863">aleka07’s buffer reuse, budgeting and tests</a>.</li>
<li><a href="https://github.com/jesdga95/basalt/pull/3521">mattmartinez #3521</a> inspired the packed layer layout. <a href="https://github.com/iamwavecut/ninfer-all/blob/025d3e285f67f60aaead8c9a0b7fe6fbef61e3e5/src/models/muse_glimmer/model.cpp#L392">iamwavecut’s ninfer-all</a> influenced selector placement. <a href="https://github.com/jesdga95/basalt/pull/1925">NektoDron #1925</a> informed reuse of restored cache pages.</li>
<li>The shared attention design draws on <a href="https://github.com/jesdga95/basalt/pull/3438">rezin77 #3438</a>, <a href="https://github.com/jesdga95/basalt/pull/3656">Bendik Arbogast #3656</a> and giveen’s work on <a href="https://github.com/jesdga95/basalt/pull/4077">INT8 tile sharing</a> and <a href="https://github.com/jesdga95/basalt/pull/4136">row scheduling</a>.</li>
</ul>
<p><a href="https://github.com/jesdga95/basalt/blob/v0.11.0/README.md#credits">Upstream acknowledgments</a> cover Strata, Infernix, ggml, llama.cpp and NInfer. See the <a href="https://github.com/jesdga95/basalt/blob/v0.11.0/LICENSE">Basalt license</a> and <a href="https://github.com/jesdga95/basalt/blob/v0.11.0/THIRD_PARTY_LICENSES">third-party notices</a>. The graphics use the <a href="https://github.com/jesdga95/basalt/blob/v0.11.0/assets/basalt-mark.svg">Basalt mark</a> and <a href="https://github.com/vercel/geist-font">Geist</a>.</p>
