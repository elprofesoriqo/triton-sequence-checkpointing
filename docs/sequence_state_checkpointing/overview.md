# Sequence state checkpointing in NVIDIA Triton Inference Server

## Purpose

Triton keeps model state between requests in a sequence. An active sequence
uses memory and occupies a scheduler slot. Its state is normally lost when the
sequence ends or the server restarts.

The project adds explicit state checkpointing. A sequence can be suspended,
removed from an execution slot, and restored without replaying previous
requests.

## Operations

The Core API provides four operations:

- `suspend` saves a sequence and releases its memory and slot.
- `resume` restores a saved sequence.
- `discard` removes a saved checkpoint.
- `status` reports session and resource usage.

`TRITONSERVER_ServerSequenceCheckpoint` accepts numeric or string sequence IDs.
Mutating operations run serially through a bounded management queue and complete
through a callback. Status is read under the scheduler lock and can complete
inline. A callback owns the returned error and JSON message and must delete them.
Callbacks must not synchronously unload the model or delete the server.
Admission closes when a queued suspend operation begins executing.

## Suspend Flow

1. Stop accepting new requests for the selected sequence.
2. Finish requests that were already accepted.
3. Wait until the backend no longer uses the state.
4. Copy the state into a separate memory buffer.
5. Send the snapshot to a bounded queue.
6. A worker writes the checkpoint to disk.
7. Release the live state and scheduler slot after the checkpoint is durably
   committed.

If the write fails, the original sequence remains active.

## Resume Flow

1. Read the checkpoint from disk.
2. Check its format, size, checksum, sequence ID, model, and state layout.
3. Reserve a scheduler slot.
4. Restore the state.
5. Continue the sequence without processing its earlier requests again.

The same checkpoint can be used after a planned server restart.

## Components

- Scheduler integration for request admission, slot ownership, and safe state
  capture.
- A bounded queue and worker threads for file operations.
- A checkpoint file format with metadata and a checksum.
- Resource limits for queued jobs, memory, saved sessions, and disk usage.
- Startup recovery that finds valid checkpoints and ignores incomplete files.
- Safe shutdown that stops workers and completes or cancels accepted jobs.

Capture waits for the backend to release every real request in the selected slot
with `RELEASE_ALL`, as well as payload completion and an empty request queue.
Released requests detach implicit-state buffers so retained request objects do
not keep the live sequence state allocated. Batcher-thread commands perform
capture, restore and slot release; I/O workers never modify slots.

A directory synchronization failure after publication or deletion leaves
durability uncertain. The affected sequence stays frozen, status reports an
error, and further storage operations are refused until the model is unloaded
and loaded again.
Other sequences may continue inference. Reload validates files actually present;
the frozen sequence has not advanced past their state.

## Configuration

Checkpointing is disabled unless the model defines
`sequence_checkpoint_directory`. Use an existing, dedicated local directory for
one model version. Recovery holds an exclusive directory lock, removes generated
stale temporary files, validates published checkpoints, and rebuilds the catalog.
Invalid published files remain on disk and count against storage limits.

All limits are explicit model parameters with positive decimal string values:

| Parameter | Meaning |
| --- | --- |
| `sequence_checkpoint_directory` | Dedicated checkpoint directory |
| `sequence_checkpoint_workers` | File worker count |
| `sequence_checkpoint_max_jobs` | Outstanding I/O jobs and management queue capacity |
| `sequence_checkpoint_max_bytes` | I/O payload reservation budget |
| `sequence_checkpoint_max_file_bytes` | Maximum encoded checkpoint size |
| `sequence_checkpoint_max_count` | Maximum stored checkpoint count |
| `sequence_checkpoint_max_disk_bytes` | Maximum stored checkpoint bytes |

The file limit must fit both the payload reservation budget and disk budget.
The payload budget excludes tensor metadata, allocator overhead, the live model
state and the temporary copy used for capture. Only one management operation
captures or restores state at a time per model. There is no checkpoint cache.

Instance updates are refused while checkpointing is enabled. Checkpoints must
be used with the same model version and state layout; replacing model weights
without changing the model version is outside the compatibility guarantee.

## Execution

The integration harness generates an ONNX accumulator model and runs against a
built Core library and an installed ONNX Runtime backend. It requires Python
with `onnx` installed. Set `CORE_BUILD`, `BACKENDS_DIR` and `ORT_LIB_DIR` to the
corresponding build and installation directories.

```sh
export LD_LIBRARY_PATH="$CORE_BUILD:$ORT_LIB_DIR"
python src/test/sequence_state_checkpoint_integration.py \
  --library "$CORE_BUILD/libtritonserver.so" \
  --backend-directory "$BACKENDS_DIR"
```

To inject a directory `fsync` failure, build the
`sequence_checkpoint_io_faults` test target, preload its library and add
`--inject-io-errors`. This changes only the test process. Production uses the
normal Linux system calls.

Use `--verbose` to show sequence outputs and control status for a demonstration.
The additional `--single-buffer --batch-size 2` scenario checks shared state
buffers and progress of an unrelated sequence while actual backend request
release is delayed by the test hooks.

## Scope

The first version supports:

- Linux and C++;
- one model instance on CPU;
- ONNX Runtime for integration tests;
- Direct Sequence Batching;
- fixed-size numeric implicit state.

## Correctness Requirements

- State is not copied or released while the backend uses it.
- Accepted requests are not lost or executed twice.
- A successful suspend releases the state and slot.
- A clean suspend failure leaves the sequence usable; uncertain durability freezes it.
- Resumed execution matches uninterrupted execution.
- Corrupt or incompatible checkpoints are rejected.
- Valid checkpoints remain available after a server restart.
- Outstanding work, reserved payload bytes and stored checkpoint count/bytes obey configured limits.
- File operations do not block unrelated inference.
- Shutdown leaves no running workers or incomplete published checkpoints.
- The complete demonstration runs on Linux or WSL2 with CPU.
