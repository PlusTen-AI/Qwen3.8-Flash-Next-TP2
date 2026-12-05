# AGENTS.md — for an AI agent installing or running this server

You are setting up Qwen's Qwen3.8-Flash-Next (NVIDIA's FP4-Local checkpoint) on two GB10 machines (DGX Spark) for a
person. This page is the whole procedure: each step, the command, what a good result looks like, and when to stop and
ask. The README has the background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`Qwen/Qwen3.8-Flash-Next`) and the API key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the checkpoint folder: report them and let the person decide. Never stop another workload to make
  room on your own. Never delete a checkpoint folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `Q38_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the engine's first build a few minutes, a
  checkpoint download ~96 GiB. Run them in the background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (rank 0, serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Whether the checkpoint (`nvidia/Qwen3.8-Flash-Next-FP4-Local`) is already on both machines, and at which path (the
   same path on both) — or only on one of them (then `cluster.weights_on`: the other reads its half from it while loading). If not: an empty or new folder with ~96 GiB free on both, and whether to download now.
3. Optional: a port other than 8888, an API key.
4. Optional, only when the person brings it up: the loop adapter (README "Loop adapter"). It is off by default and a
   community fine-tune: with it on, every answer of the server is the fine-tune's, not the official model's. Never
   turn it on unasked.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
command -v rsync                                       # copies the repo and the checkpoint (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person. Each machine also needs ~25 GB of
disk for the image.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough; the port's second half is found by itself.
If the CX7 interfaces have no IPv4 address, stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Qwen3.8-Flash-Next-TP2.git && cd Qwen3.8-Flash-Next-TP2
cp serve.local.toml.example serve.local.toml
```

Set the three required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# weights_on = "worker"           # only when the weight files are on one machine: "head" / "worker"

[paths]
weights = "/path/to/Qwen3.8-Flash-Next-FP4-Local"   # the same path on both machines
```

Every other setting (port, API key, slots, context) is in `serve.toml` or `serve.model.toml` with its default and a
comment; copy only what differs into `serve.local.toml`, under the same `[section]`.

Checkpoint missing: download it (`HF_TOKEN` is used if set). It fetches `nvidia/Qwen3.8-Flash-Next-FP4-Local` at its
pinned commit (`b9ce18a6`); `paths.weights` must be an empty or new folder for it.

```sh
nohup ./start.sh download > download.log 2>&1 &   # into paths.weights on the head (weights_on: on that machine), then copied to the other (weights_on: its small files)
tail -f download.log
```

It builds the image first, then prints a progress line every 30 s (the full log is under `.work/results/setup/`).
Expect hours on a slow line. It ends with `[download] checkpoint on both nodes · 21 shards · 95 GiB`. An access error
(401 / 403) in the log: the person accepts the checkpoint's terms on Hugging Face and sets `HF_TOKEN`. If it fails
part-way, stop and report: a rerun downloads only into an empty folder (one that already has a `config.json` is taken
as downloaded), so the person decides what happens to the partial folder.

Nothing else is needed beside the checkpoint: the MTP draft head and the vision tower are in it.

Loop adapter (only if the person asked for it in question 4): add `[loop] adapter = "loop/ckpt_final.safetensors"` to
`serve.local.toml`, then run `./start.sh download` — it fetches the adapter's two files (inside the engine image, never
on the host) into the checkpoint folder's `loop/` where the weight files are (both machines with `weights_on = "both"`,
else that one machine only), checks their sha256 and ends with a `[download] … loop/ckpt_final.safetensors …` line
(files already there are kept). The start then prints a `[loop] on · …` line;
a `[loop]` error names the rank and what is missing or wrong there. At hand-over, say that the loop adapter is on.

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml` |
| `model` | `cluster.world` is not 2: this engine runs on two machines; remove `world` / `nodes` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping on a rail failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process, or under ~100 GiB available: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports (29611–29612 on the head, 29650 on the worker) are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port`) in `serve.local.toml`. The vision tower also takes `nccl_port` + 2 (29613) on the head; this line does not check it |
| `weights` | missing, or not the same files on both machines (with `weights_on`: the weight files on that one, the small files on the other): `./start.sh download` copies the head's to the worker |
| `server` / `idle CPU` | the server is already running (a note); an idle server above 3% CPU: report it |

`image … built here on the first start` and `… copied from the head on the first start` are notes, not errors.

## 5. Start

```sh
nohup ./start.sh > start.log 2>&1 &      # first start: image build + copy to the worker + engine build
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (later starts about 1 min). If a rank stops, both go down
and the line names the log folder (`.work/results/serve/`); read the last lines there and report them. `not ready in
900 s`: something else holds memory or the GPU — run step 4 again and report.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", "busy": 0, ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.8-Flash-Next", "messages": [{"role": "user", "content": "What is the capital of France?"}],
       "reasoning_effort": "none"}'
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke     # every line ok, exit code 0
```

With an API key, add `-H "Authorization: Bearer $KEY"` to the chat request and `--key "$KEY"` to `server_check.py`
(`/health` stays open).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `Qwen/Qwen3.8-Flash-Next`, the key if set, and the weights
  (`nvidia/Qwen3.8-Flash-Next-FP4-Local`).
- Context: 655,360 tokens a request (set this as the context length in agent clients; up to 1,048,576 with
  `server.context`); a request without `max_tokens` may write up to 131,072.
- Thinking is on by default. `reasoning_effort`: `none` / `no_think` = off; `minimal` / `low` = low; `medium` =
  medium; `high` / `xhigh` / `max` or not sent = xhigh (the template's top level). No thinking budget by default (a
  request's `thinking_token_budget` sets one). The reasoning comes back as `reasoning` (also `reasoning_content`).
- Images and video: `image_url` / `video_url` parts in user messages as `data:` URLs (`http(s)://` only with
  `vision.fetch_urls`); up to 32 a request.
- Up to 8 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Qwen3.8-Flash-Next-TP2) helps the project
  (ask; do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls qwen38-plus` on both machines).
  From 0.1.7: its `serve.local.toml` keeps working (`server.draft_depth` / `server.kv_pool` are read as
  `decode.drafts` / `patches.kv_pool`); the first start after the update compiles the engine and makes the tensor
  table again (a few minutes; the image tag stays the same).
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `qwen38-plus` tags and delete the repo folder (its
  `.work/` holds the build, the tensor table and the logs). Ask before deleting the checkpoint.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/iface.md](docs/iface.md) and [CHANGELOG.md](CHANGELOG.md) first.
