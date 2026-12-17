<!--
# Copyright 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
-->

[![License](https://img.shields.io/badge/License-BSD3-lightgrey.svg)](https://opensource.org/licenses/BSD-3-Clause)

# Triton Sequence Checkpointing

Durable suspend and resume for stateful inference sequences, built into the
core library of [NVIDIA Triton Inference
Server](https://github.com/triton-inference-server/core).

This is an operating systems university project by Igor Jankowski. It is an
independent repository, developed separately from the official Triton project
and not affiliated with or endorsed by NVIDIA.

## The problem

Triton can keep model state on the server between the requests of a sequence
(*implicit state*). While a sequence is open it occupies memory and a scheduler
slot, even when idle. The state is lost when the sequence ends or the server
restarts.

With this project a sequence can be **suspended**: its state is written durably
to disk, and its memory and slot are released for other work. It can later be
**resumed**, also after a planned server restart, without replaying the earlier
requests.

## What it adds

| Operation | Effect |
| --- | --- |
| `suspend` | Drains the sequence, saves its state, then releases memory and slot |
| `resume` | Validates the checkpoint, reserves a slot and restores the state |
| `discard` | Deletes a stored checkpoint |
| `status` | Reports the sequence phase and resource usage |

All four are exposed through one asynchronous C API function,
`TRITONSERVER_ServerSequenceCheckpoint`, declared in
[tritonserver.h](include/triton/core/tritonserver.h).

Operating systems topics covered:

- **Synchronization:** an admission barrier, draining of in-flight requests and
  state access only from the batcher thread.
- **Bounded producer-consumer I/O:** a worker pool with job and byte limits that
  rejects excess work instead of growing.
- **Durable files:** temporary file, `fsync`, atomic publication with `linkat`,
  directory `fsync`, and CRC32C validation.
- **Recovery:** an exclusive directory lock, stale file cleanup and a catalog
  scan at startup.
- **Failure handling:** a clean failure leaves the sequence usable; uncertain
  durability freezes it instead of risking divergent state.

## How it works

```mermaid
flowchart LR
    A[Active sequence] -->|suspend| B[Pause admission<br/>and drain]
    B --> C[Copy state]
    C --> D[Worker writes file<br/>and calls fsync]
    D --> E[Release memory<br/>and slot]
    E --> F[(Checkpoint<br/>on disk)]
    F -->|resume| G[Validate and<br/>restore state]
    G --> A
```

The [design overview](docs/sequence_state_checkpointing/overview.md) describes
the complete flows, configuration and correctness requirements.

## Where the code is

| Path | Role |
| --- | --- |
| [sequence_checkpoint.cc](src/sequence_batch_scheduler/sequence_checkpoint.cc) | Configuration and control of all four operations |
| [sequence_batch_scheduler.cc](src/sequence_batch_scheduler/sequence_batch_scheduler.cc) | Admission barrier, request draining and slot ownership |
| [sequence_state_snapshot.cc](src/sequence_state_snapshot.cc) | Capture and restore of state tensors |
| [sequence_state_checkpoint_executor.cc](src/sequence_state_checkpoint_executor.cc) | Bounded queue and I/O workers |
| [sequence_state_checkpoint_store.cc](src/sequence_state_checkpoint_store.cc) | File format, durability and recovery |
| [src/test](src/test) | Component tests, fault injection and the integration scenario |

The rest of the repository is the Triton core library. To list only the project
commits, run `git log --author="Igor Jankowski"`.

## Build

Requirements: Linux or WSL2, CMake 3.31.8 or newer, a C++20 compiler, and the
[Triton build
dependencies](https://github.com/triton-inference-server/server/blob/main/docs/customization_guide/build.md).

```sh
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install" \
  -DTRITON_CORE_HEADERS_ONLY=OFF
cmake --build build --target install
```

The upstream `common` and `third_party` repositories are downloaded during the
build.

## Enable checkpointing

Checkpointing is off by default. Enable it in the model's `config.pbtxt` by
setting the directory and every limit:

```
parameters { key: "sequence_checkpoint_directory" value { string_value: "/var/lib/triton/checkpoints/model-1" } }
parameters { key: "sequence_checkpoint_workers" value { string_value: "2" } }
parameters { key: "sequence_checkpoint_max_jobs" value { string_value: "4" } }
parameters { key: "sequence_checkpoint_max_bytes" value { string_value: "67108864" } }
parameters { key: "sequence_checkpoint_max_file_bytes" value { string_value: "16777216" } }
parameters { key: "sequence_checkpoint_max_count" value { string_value: "64" } }
parameters { key: "sequence_checkpoint_max_disk_bytes" value { string_value: "1073741824" } }
```

The directory must already exist and be used by only one model version.

## Test

Component tests cover snapshots, the file store and the I/O executor. With
`CORE_BUILD` set to the directory that contains `libtritonserver.so`:

```sh
"$CORE_BUILD/test/sequence_state_snapshot_test"
```

The integration scenario runs a real ONNX Runtime model. It needs Python with
`onnx` and an installed Triton ONNX Runtime backend. Set `BACKENDS_DIR` to the
backend directory and `ORT_LIB_DIR` to the ONNX Runtime libraries:

```sh
export LD_LIBRARY_PATH="$CORE_BUILD:$ORT_LIB_DIR"
python src/test/sequence_state_checkpoint_integration.py \
  --library "$CORE_BUILD/libtritonserver.so" \
  --backend-directory "$BACKENDS_DIR" \
  --verbose
```

It checks slot reuse, equivalence with uninterrupted execution, server restart,
corrupt files, concurrent requests and resource limits.

## Scope

Supported: Linux, one CPU model instance, Direct sequence batching and
fixed-size numeric state. Not supported: GPU state, the Oldest scheduling
strategy, iterative sequences, string or variable-size state, and HTTP or gRPC
endpoints, which belong to the separate Triton server repository.

## License and attribution

Based on [triton-inference-server/core](https://github.com/triton-inference-server/core),
Copyright NVIDIA CORPORATION & AFFILIATES, under the BSD 3-Clause license. The
original [LICENSE](LICENSE), copyright notices and commit history are preserved.
