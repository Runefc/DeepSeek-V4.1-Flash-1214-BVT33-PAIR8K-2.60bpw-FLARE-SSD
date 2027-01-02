# DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 with Engram on SSD

**31,659 tok/s prefill at 128K context and 1,149 tok/s decode with 16 users, on a machine with 128 GB of RAM.**

Quality testing


GPQA Diamond: 93.9% - Native: 93.4% 

DeepSWE 1.1: 81,4% - Native: 83%

LiveCodeBench v6: 93.5% - Native: 93,1%



This write-up covers the performance I've achieved and the settings I've found beneficial.

There is a newer build of this model, BVT4.1, which is faster on the same machine. See [my BVT4.1 write-up](https://github.com/Runefc/DeepSeek-V4.1-Flash-1214-BVT4.1-HYB-E4M3-2.54bpw-QAD-FLARE-SSD).

## Results

Measured using `lil-bench 1.7.1`, `standard/1` profile, with both GPUs at 600 W and stock clocks. I ran the benchmark three times.

FLARE's 24 GiB Engram cache was already warm, so unfamiliar text can be slower due to additional SSD reads.

| Test | Average of 3 runs | Published run | Range across 3 runs |
|---|---:|---:|---:|
| Prefill, 32K | 30,751 tok/s | 30,901 tok/s | 30,624–30,901 |
| Prefill, 128K | 31,659 tok/s | 31,679 tok/s | 31,611–31,686 |
| Decode, 1 user | 210.2 tok/s | 215.0 tok/s | 207.3–215.0 |
| Decode, 16 users | 1,148.6 tok/s | 1,166.8 tok/s | 1,128.0–1,166.8 |

In the published run, time to first token was 1.06 s at 32K and 4.14 s at 128K.

[Detailed benchmark results](https://flare.local-inference-lab.ai/bench/runs/WYpO47HhAP7e)

### Decode at different context lengths

Aggregate throughput in tok/s, average of the three runs:

| Context per user | C1 | C8 | C16 |
|---|---:|---:|---:|
| 0K | 210.2 | 898.4 | 1,148.6 |
| 64K | 210.1 | 835.8 | 1,165.2 |
| 128K | 212.7 | 905.7 | 1,161.4 |

Long context barely affects decode throughput in these tests. The KV cache holds 4.13M tokens, allowing all 16 users to run at 128K context with room to spare.

C8 showed the most variation across the three runs, ranging from approximately 781 to 1,101 tok/s across the tested context lengths.

## Everyday performance

These are additional, workload-specific tests at 500 W, which is how I normally run the cards. They use a different methodology from lil-bench.

| Workload | Result |
|---|---:|
| Prefill, unfamiliar text, ~58K tokens | 15,057 tok/s |
| Prefill, unfamiliar text, ~100K tokens | 20,955 tok/s |
| Prefill, unfamiliar text, ~236K tokens | 18,058 tok/s |
| Prefill, repeated ~100K prompt, warm Engram | 26,890 tok/s |
| Prefill, ~236K prompt, later warmed run | 25,692 tok/s |
| 16 users writing code, sustained aggregate | 1,321 tok/s |
| 16 users writing Danish, sustained aggregate | 1,085 tok/s |
| Single-user code, sustained | 313 tok/s |
| Single-user Danish, per-request decode | 261 tok/s |

Code generation tends to be faster, consistent with the higher MTP acceptance observed during testing.

## Hardware and software

| Component | Configuration |
|---|---|
| GPUs | 2x RTX PRO 6000 Blackwell Workstation, 96 GB each |
| GPU connectivity | PCIe 5.0 x16, no NVLink |
| CPU | AMD Threadripper PRO 7965WX, 24 cores |
| RAM | 128 GB DDR5 ECC |
| Storage | 2x Kingston KC3000 4 TB, ZFS mirror |
| OS | Ubuntu, kernel 7.0 |
| NVIDIA driver | 595.99.02, open kernel modules |
| Engine | FLARE 0.7.11 |
| Model | [DeepSeek-V4.1-Flash-1214-BVT33-PAIR8K-2.60bpw-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-BVT33-PAIR8K-2.60bpw-FLARE) |
| Model revision | `9288ceff2e3c` |

## Storage optimisations

| Setting | Value |
|---|---|
| ZFS `recordsize` | 16K (default: 128K) |
| ZFS `primarycache` | metadata |
| ZFS `compression` | off |
| ZFS `atime` | off |
| ZFS ARC limit | 16 GiB |
| `zfs_vdev_sync_read_max_active` | 64 (default: 10) |
| FLARE Engram cache | 24 GiB |
| FLARE Engram workers | 8 |

### ZFS recordsize

Create a dedicated ZFS dataset with a 16K recordsize and copy the Engram tables to it. Make FLARE read the tables from the new dataset.

Copying is necessary because changing the recordsize does not rewrite existing data.

Engram performs many small random lookups, so large ZFS records can cause significant read amplification.

Using `primarycache=metadata` avoids unnecessary duplication of cached table data between ZFS ARC and FLARE's own cache.

### ZFS read queue

Increasing the synchronous read queue depth from 10 to 64 was particularly beneficial for SSD throughput.

```bash
echo 64 | sudo tee /sys/module/zfs/parameters/zfs_vdev_sync_read_max_active
```

To make the queue setting and ARC limit persistent, add the following to a ZFS configuration file in `/etc/modprobe.d/`:

```text
options zfs zfs_vdev_sync_read_max_active=64
options zfs zfs_arc_max=17179869184
```

Rebuild the initramfs if ZFS loads from it.

## FLARE configuration

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_DEVICE_MAX_CONNECTIONS=32

flare run /models/ds41-flash-1214/model.safetensors \
  --publisher-keys /models/ds41-flash-1214/publisher.json \
  --deployment gb202-tp2-dcp2 \
  --gpus 0,1 \
  --max-concurrency 16 \
  --mtp-draft-tokens 7 \
  --scheduler-policy balanced \
  --embedding-table-storage disk \
  --embedding-table-cache-size 24G \
  --embedding-table-workers 8 \
  --prefix-cache-memory 0 \
  --bypass-performance-check \
  --no-advertise
```

Notes:

- `--bypass-performance-check` is needed on my setup because FLARE's host performance check fails. Try without it first.
- When using Docker, make sure the seccomp profile allows the `io_uring` operations required by FLARE.
- `--prefix-cache-memory 0` disables warm host-memory retention of prefix checkpoints and prepared inputs, leaving more RAM available for Engram.

## Impact of the storage optimisations

Time to first token during earlier exploratory tests with a 250K-token prompt:

| Configuration | TTFT |
|---|---:|
| ZFS 4K recordsize | 37.0 s |
| ZFS 16K recordsize | 30.7 s |
| ZFS 16K with 8 Engram workers | 25.8 s |
| ZFS synchronous read queue: 10 | 25.8 s |
| ZFS synchronous read queue: 16 | 19.5 s |
| ZFS synchronous read queue: 32 | 13.6 s |
| ZFS synchronous read queue: 64 | 12.3 s |

The 16K recordsize performed better than 4K on my setup. Increasing Engram workers and the synchronous read queue also made a significant difference.

These were sequential exploratory tests, not repeated benchmarks with independently controlled cache conditions. The results should therefore be treated as tuning observations rather than exact isolated performance gains.

## What didn't help much

- **Pre-filling the Engram cache:** Processing 3 million tokens of real text improved subsequent long-document prefill from approximately 20,400 to 24,300 tok/s. However, the decode results showed no consistent improvement. I don't consider it worth doing at every startup.
- **CUDA clock override (`nvidia-smi -cc 1`):** Not supported on my cards.

## Current bottlenecks

- **Decode:** SSD access does not appear to be the dominant bottleneck once the Engram cache is warm. Profiling suggests that much of the remaining latency comes from overhead per decoding step, although I haven't isolated the exact cause.
- **Prefill:** The GPUs frequently reach their power limit, even at 600 W. With unfamiliar text, additional SSD reads also affect prefill throughput.

## Limitations

- This is a single workstation.
- The published benchmark achieved the highest empty-context C1 and C16 decode throughput across three runs.
- All three standard benchmarks used a warmed Engram cache.
- I only tested ZFS, so the recordsize optimisation is specific to that filesystem.
- Private system identifiers were redacted from the uploaded benchmark metadata. The performance measurements were not changed.

## Closing notes

I suspect there might still be a bit more performance left to squeeze out, but I'm happy with the results for now.

Hopefully this is useful to others running this model with similar RAM constraints.

Great work by the [Local Inference Lab](https://huggingface.co/local-inference-lab) team!

## License

[MIT](LICENSE)
