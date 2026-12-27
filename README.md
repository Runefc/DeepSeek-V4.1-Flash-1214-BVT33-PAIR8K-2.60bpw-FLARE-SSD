# DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 with the n-gram tables on SSD

**31,679 tok/s prefill at 128K context and 1,167 tok/s decode with 16 users, on a machine with 128 GB of RAM.**

DeepSeek-V4.1-Flash has about 189 GiB of n-gram (Engram) lookup tables. The model card recommends keeping them in RAM, which takes a host with at least 320 GiB. I don't have that, so mine are read from NVMe while the model runs. This page shows how fast that is and which storage settings I used, in case it helps others with similar RAM limits.

## Results

lil-bench 1.7.1, `standard/1` profile. Cards at 600 W with stock clocks. I ran it three times; the table shows the published run and the range across all three. **FLARE's 24 GiB table cache was already warm**, so new text will be slower ([see below](#what-to-expect-in-daily-use)).

| Test | Published run | Range, 3 runs |
|---|---:|---:|
| Prefill, 32K prompt | 30,901 tok/s | 30,624 to 30,901 |
| **Prefill, 128K prompt** | **31,679 tok/s** | 31,611 to 31,686 |
| Decode, 1 user | 215.0 tok/s | 207.3 to 215.0 |
| Decode, 16 users (total) | 1,166.8 tok/s | 1,128.0 to 1,166.8 |

- Time to first token was 1.06 s at 32K and 4.14 s at 128K.
- My run: [`WYpO47HhAP7e`](https://flare.local-inference-lab.ai/bench/runs/WYpO47HhAP7e), with the full launch command, hardware and logs

### Decode at every context length

Total tok/s across all users, from the published run:

| Context per user | 1 user | 8 users | 16 users |
|---|---:|---:|---:|
| Empty | 215.0 | 813.8 | 1,166.8 |
| 64K | 215.2 | 805.4 | 1,166.5 |
| 128K | 213.6 | 809.8 | 1,161.2 |

Long context barely slows it down. The KV cache holds 4.13 million tokens, so all 16 users fit at 128K with room to spare. The 8-user results varied most between my three runs, from 781 to 1,101 tok/s.

## What to expect in daily use

The benchmark ran with a warm table cache. Completely new documents need more reads from the SSD. These are my own tests at 500 W, which is how I normally run the cards:

| Test | Result |
|---|---:|
| Prefill, completely new text, 64K to 256K | about 17,000 to 20,000 tok/s |
| Prefill, 256K, tables already cached | about 25,700 tok/s |
| 16 users writing code (total) | 1,321 tok/s |
| 16 users writing Danish (total) | 1,085 tok/s |
| 1 user writing code | 313 to 382 tok/s |
| 1 user writing Danish | 216 to 261 tok/s |

Code is faster because the model's built-in draft tokens (MTP) are accepted more often.

## Hardware and software

| Part | Used here |
|---|---|
| GPUs | 2x RTX PRO 6000 Blackwell Workstation, 96 GB each, PCIe 5.0 x16, no NVLink |
| CPU | Threadripper PRO 7965WX, 24 cores |
| RAM | 128 GB DDR5 ECC (123 GiB usable) |
| Table storage | ZFS mirror of 2x Kingston KC3000 4 TB |
| OS | Ubuntu, kernel 7.0 |
| NVIDIA driver | 595.99.02, open kernel modules |
| Engine | FLARE 0.7.11 |
| Model | [DeepSeek-V4.1-Flash-1214-BVT33-PAIR8K-2.60bpw-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-BVT33-PAIR8K-2.60bpw-FLARE), revision `9288ceff2e3c` |

## Setup

The storage settings at a glance:

| Setting | Value |
|---|---|
| ZFS `recordsize` for the tables | 16K (default: 128K) |
| ZFS `primarycache` | `metadata` |
| ZFS `compression` | off |
| ZFS ARC limit | 16 GiB |
| `zfs_vdev_sync_read_max_active` | 64 (default: 10) |
| FLARE table cache | 24 GiB |
| FLARE table workers | 8 |

Increasing FLARE's table workers to 8 and the ZFS synchronous read queue from 10 to 64 were particularly beneficial for SSD throughput.

### 1. Put the tables on their own ZFS dataset

This was the most important step. The engine does many small random lookups, and ZFS's default 128K records make it read far more than it needs. I measured up to about 45x.

```bash
sudo zfs create \
  -o recordsize=16K \
  -o primarycache=metadata \
  -o compression=off \
  -o atime=off \
  -o mountpoint=/tank/engram-16k \
  tank/engram-16k
```

`primarycache=metadata` stops ZFS from keeping a second copy of the data in RAM, since FLARE has its own cache.

Copy these four files (about 183 GiB) to the dataset, keeping the folder structure. Copy them after creating it, because `recordsize` only applies to newly written files:

```text
weights/shard-00/engram-0-weights.safetensors
weights/shard-00/engram-1-weights.safetensors
weights/shard-01/engram-0-weights.safetensors
weights/shard-01/engram-1-weights.safetensors
```

Then make the copies appear at the original paths. I use read-only bind mounts into the container.

### 2. Let ZFS read more in parallel

The default is 10 synchronous reads at a time per disk. I use 64:

```bash
echo 64 | sudo tee /sys/module/zfs/parameters/zfs_vdev_sync_read_max_active
```

This lasts until reboot. To keep it, add `options zfs zfs_vdev_sync_read_max_active=64` to a file in `/etc/modprobe.d/`, and rebuild the initramfs if ZFS loads from it.

### 3. Start FLARE with the tables on disk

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

- **`--bypass-performance-check`:** FLARE's host check fails on my machine, so I skip it. Try without it first.
- **Docker:** FLARE needs `io_uring`, which Docker's default seccomp profile blocks. I use a custom profile that allows it.
- **Prefix cache:** `0` turns off the RAM copy of the prefix cache, leaving that memory for the tables.

## What each change gave

Time to first token on text the engine had not seen before, at 500 W:

| Change | Prompt | Before | After |
|---|---|---:|---:|
| Tables moved from 128K to 16K records | 74K | 41 s | 16 s |
| 24G cache, 8 workers and ZFS read queue of 64 | 64K | 9.2 s | 3.8 s |
| Same three changes | 256K | 31.5 s | 13.1 s |

The last two rows show the cache, workers and read queue changed together. In my testing, the workers and the read queue were particularly beneficial, but this table doesn't split out their individual effect. The first row was measured on FLARE 0.7.8 and the others on 0.7.11, so the rows shouldn't be combined.

## What didn't help

- **Filling the table cache in advance:** 3 million tokens of real text took the cache from 33% to 75% full. Long document prompts went from 20,400 to 24,300 tok/s, but decode didn't change. It wasn't worth adding to every startup.
- **Raising the memory clock with `nvidia-smi -cc 1`:** these cards don't support it.

## What limits it now

- **Decode:** neither compute nor memory bandwidth is full. The SSD accounts for only about 6 to 8% of the time. The rest looks like fixed time per step, about 10 to 11 ms with one user.
- **Prefill:** at 500 W, the power limit. On completely new text, about a quarter of the time is spent waiting for the SSD.

## Limitations

- This is one machine. The published result is the best of three runs, and all three had a warm table cache.
- I haven't run the same machine with the tables in RAM, because they don't fit.
- I only tested ZFS. The 16K record advice is specific to it.

## Closing notes

There may be a bit more performance to find, but I'm happy with this for now. If you run a similar setup, I'd like to see your numbers.

## Credits

Thanks to [Local Inference Lab](https://huggingface.co/local-inference-lab) for the model build, lil-bench and the results database. Great work!

## License

[MIT](LICENSE)
