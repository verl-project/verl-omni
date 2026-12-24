# Check a V1 diffusion TransferQueue checkpoint step

From the repository root, point the preflight to a saved training step before
resuming an asynchronous V1 diffusion run.

```bash
python3 tools/v1_tq_checkpoint/check_tq_checkpoint_step.py /path/to/global_step_7
```

The command emits one JSON record with the checkpoint step, queue step, status
and reason. It compares the step in the directory name with
`transfer_queue/metadata.json` at `user_metadata.global_steps`.

| Exit | Status | Interpretation |
| --- | --- | --- |
| 0 | `match` | The named checkpoint step equals the saved TransferQueue step. |
| 2 | `mismatch` or `invalid` | The step numbers differ, or the checkpoint path or manifest is invalid. |
| 3 | `unverified` | There is no queue snapshot, or the snapshot has no step metadata. |

This tool uses the Python standard library. It reads the manifest without
starting Ray, deserializing model or DataLoader state, modifying checkpoint
files, or participating in restore. A matching step alone does not establish
that the files belong to the same run. An older checkpoint without queue
metadata remains distinguishable from an explicit mismatch.
