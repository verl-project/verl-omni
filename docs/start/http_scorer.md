(http_scorer)=
# Using an External HTTP Scorer Service

Last updated: 12/21/2026

VeRL-Omni ships a generic HTTP reward client (`verl_omni.utils.reward_score.http_scorer_client`) that sends generated images to an external scorer service over HTTP and returns the score. This is useful when your reward model is too large to co-locate with training, needs a different runtime (e.g., a separate GPU pool), or is shared across multiple experiments.

Audio rollouts use `verl_omni.utils.reward_score.audio_http_scorer_client`.
That client sends JSON containing a base64-encoded float32 waveform,
`sample_rate`, target `prompt`, and scalar metadata. The service returns a JSON
object with a finite `score` and optional diagnostics:

```json
{
  "protocol_version": "1",
  "waveform_f32_base64": "...",
  "num_samples": 24000,
  "sample_rate": 24000,
  "prompt": "Text to synthesize",
  "metadata": {"id": "stable-id"}
}
```

The endpoint must return `{"score": 1.25}` and may include additional scalar
diagnostics. The client retries only transient network, timeout, HTTP 408/429,
and 5xx failures; malformed or non-finite responses fail closed.

GenEval rewards use a dedicated client for Flow-GRPO's GenEval server; see
{ref}`geneval-http-scorer`.

## How it works

```text
┌──────────────┐        pickle payload         ┌──────────────────┐
│  VeRL-Omni   │  ──── POST (bytes) ────────►  │  Scorer Service  │
│  (training)  │                               │  (Flask/Gunicorn)│
│              │  ◄─── pickle response ──────  │                  │
└──────────────┘                               └──────────────────┘
```

1. During reward computation, the client converts the generated image tensor to JPEG bytes (offloaded to a thread pool to avoid blocking the async event loop).
2. The JPEG bytes and prompt are packed into a pickle payload and sent via HTTP POST.
3. The scorer service runs inference and returns scores in a pickle response.

Since `compute_score` is an `async` function and `RewardLoopWorker.compute_score_batch` uses `asyncio.gather`, all samples in a batch hit the server concurrently — no serial bottleneck.

## Scorer service protocol

The HTTP scorer client (`http_scorer_client.py`) communicates with external reward services using a pickle-based protocol, following the interface defined in [flow_grpo](https://github.com/yifan123/flow_grpo#3-reward-preparation). A reference implementation is available at [deepgen_rl/ocr_scorer_service](https://github.com/deepgenteam/deepgen_rl/tree/main/rewards_services/api_services/ocr_scorer_service).

### Request

The client sends a **POST** request with body = `pickle.dumps(payload)` where:

```python
payload = {
    "images": [bytes, ...],   # List of JPEG-encoded image bytes
    "prompts": [str, ...],    # List of prompt strings (same length as images)
    "metadata": {},           # Reserved for future use
}
```

### Response

The service must return `pickle.dumps(response)` where:

```python
# Success (HTTP 200):
response = {"scores": [float, ...]}  # One score per image, typically in [0, 1]

# Error (HTTP 200 with error key, or HTTP 5xx):
response = {"error": "description of what went wrong"}
```

Any service that implements this interface can be used as a reward function — PaddleOCR, HPSv3, aesthetic scorers, CLIP-based scorers, etc. The service runs independently and can use any framework (PaddlePaddle, PyTorch, ONNX, etc.) without conflicting with the training environment.

## Setting up a scorer service

A reference implementation is available at [deepgen_rl/ocr_scorer_service](https://github.com/deepgenteam/deepgen_rl/tree/main/rewards_services/api_services/ocr_scorer_service). Each service follows the same Flask + Gunicorn pattern:

```bash
# Clone and start the OCR scorer service
cd rewards_services/api_services/ocr_scorer_service
pip install -r requirements.txt
gunicorn -c gunicorn.conf.py 'app:create_app()'
```

The default port is configured in each service's `gunicorn.conf.py`. You can also write your own service — just implement the pickle-based protocol above (see [flow_grpo reward preparation](https://github.com/yifan123/flow_grpo#3-reward-preparation) for the specification).

## Configuring VeRL-Omni to use the HTTP scorer

In your training launch script, configure the reward function to point to `http_scorer_client` and pass the `server_url`:

```bash
python3 -m verl_omni.trainer.main_diffusion_v1 \
    ...
    "+reward.reward_functions.my_reward.path=pkg://verl_omni.utils.reward_score.http_scorer_client" \
    '+reward.reward_functions.my_reward.name=compute_score' \
    '+reward.reward_functions.my_reward.weight=1.0' \
    '+reward.reward_functions.my_reward.required=true' \
    "+reward.reward_functions.my_reward.server_url=http://<scorer-host>:<port>" \
    '+reward.reward_functions.my_reward.max_retries=2' \
    '+reward.reward_functions.my_reward.retry_backoff=0.5' \
    ...
```

Key points:

- **`path`**: Module path using the `pkg://` prefix.
- **`name`**: The async function to call (`compute_score`).
- **`weight`**: Reward weight when combining multiple reward functions.
- **`required`**: Controls what happens when this scorer fails. Set it to `true` to stop training. If it is `false` (the default), the reward manager sets the score to `0` and continues.
- **`server_url`**: Full URL of your scorer service (no trailing slash).
- **`max_retries`**: Number of retries after the initial attempt (default: `2`, for at most 3 attempts total).
- **`retry_backoff`**: Initial retry delay in seconds (default: `0.5`). The delay doubles after each failed attempt.

The client retries connection and response-transfer failures, timeouts, and HTTP 408/429/5xx responses. It fails immediately without retrying for other 4xx responses, HTTP 200 responses containing an `error` field, and malformed success responses. Once the retry budget is exhausted, the final error is passed to the reward manager, where `required` determines whether training stops or continues with a zero score.

Any extra key-value pairs added under the same reward function config are forwarded as `**kwargs` to `compute_score`.

## Full example

See the example script: `examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_reward_server.sh`. That script still launches the deprecated v0 entry (`main_diffusion` with `trainer.use_v1=false`).

This script trains Qwen-Image with FlowGRPO using an external OCR reward server.

```bash
# 1. Start external OCR reward server (separate process/machine)
# See: https://github.com/deepgenteam/deepgen_rl/tree/main/rewards_services/api_services/ocr_scorer_service
# The service interface follows: https://github.com/yifan123/flow_grpo#3-reward-preparation
cd rewards_services/api_services/ocr_scorer_service
bash run.sh  # Starts on port 19082

# 2. Prepare data (stores full prompt as ground_truth for HTTP service)
python examples/flowgrpo_trainer/data_process/qwenimage_ocr_http_service.py \
    --input_dir ~/dataset/ocr/ --output_dir ~/data/ocr_http

# 3. Run training
OCR_REWARD_SERVER_URL=http://<server-ip>:19082 \
    bash examples/flowgrpo_trainer/qwen_image/run_qwen_image_ocr_reward_server.sh
```

## Notes

- The HTTP client reuses a single `aiohttp.ClientSession` across calls to avoid per-request connection overhead.
- Image serialization (tensor to PIL to JPEG) is offloaded to a thread pool via `asyncio.loop.run_in_executor` so it does not block the reward manager's async event loop.
- Each attempt has a 120-second timeout. With the default retry settings, a persistent retryable failure can make three attempts before it is reported.
- Reward-server profiling (`reward.reward_model.rollout.profiler.*`, see the [profiler guide](../perf/profiler.md)) only covers model-backed rewards served by VeRL-Omni. With an HTTP scorer, reward inference runs inside your external service — profile it there.

(geneval-http-scorer)=
## GenEval scorer

Use `compute_score_geneval` to train on the partial rewards from
[Flow-GRPO's GenEval server](https://github.com/yifan123/reward-server).
Each request sends one JPEG image and the prompt's GenEval metadata.
For a prompt that asks for two dogs, detecting one dog earns a training
reward of `0.5` and a strict result of `0`.

### Start the GenEval server

```{warning}
The server unpickles requests and the client unpickles replies.
[Unpickling untrusted data can run arbitrary code](https://docs.python.org/3/library/pickle.html).
Keep the server on loopback and allow only trusted clients to connect.
For a remote server, use an authenticated tunnel such as SSH.
```

Install the [server dependencies](https://github.com/yifan123/reward-server#install)
in a separate environment. The server uses Python 3.10, PyTorch 2.1.2 with
CUDA 12.1, `mmcv-full` 1.x, and MMDetection 2.x. If you build `mmcv-full`
from source, set `TORCH_CUDA_ARCH_LIST` for your GPUs, such as `9.0` for H100.

Before you start Gunicorn, make these changes in the reward-server repository.

1. From the repository root, run `mkdir -p ./model/mask2former2` in place of
   the README's `mkdir -r` command. Then run the README's `wget` command to
   download the Mask2Former checkpoint.
2. In `reward_server/gen_eval.py`, set `MY_CONFIG_PATH` to the absolute path
   of the detector config file. The server resolves relative config paths
   from the installed `mmdet` package directory. Set `MY_CKPT_PATH` to the
   absolute path of the `model/mask2former2` directory.
3. Edit `gunicorn.conf.py` and set `NUM_DEVICES` to the number of GPUs the
   server can use. For one GPU, change the default of `8` to `NUM_DEVICES = 1`.
   Gunicorn starts one synchronous worker per GPU. The config sets each
   worker's `CUDA_VISIBLE_DEVICES` itself, starting at GPU 0. If training
   shares a GPU with the server, reserve memory for both processes.

Start the server from the reward-server directory.

```bash
gunicorn "app_geneval:create_app()"
```

In a second terminal, run `python test/test_geneval.py` from the same
directory and environment. Check the returned scores against the
[upstream example](https://github.com/yifan123/reward-server#usage).
The default endpoint is `http://127.0.0.1:18085`. To use that URL from
a remote reward worker, run `ssh -N -L 18085:127.0.0.1:18085 <server-host>`
on the worker's host.

### Configure the V1 trainer

Save `train_metadata.jsonl` and `test_metadata.jsonl` from the
[Flow-GRPO GenEval dataset](https://github.com/yifan123/flow_grpo/tree/main/dataset/geneval)
in `~/data/geneval`. From the training repository root, run the preprocessing
script in your training environment.

```bash
mkdir -p ~/data/geneval/sd3
python examples/flowgrpo_trainer/data_process/sd3_geneval.py \
    --input_dir ~/data/geneval \
    --output_dir ~/data/geneval/sd3
```

The script writes `train.parquet` and `test.parquet`. Each row stores the
full metadata as a JSON string in `reward_model.ground_truth`. The client
checks that `tag` and `prompt` are strings and that `include` is a nonempty
list. Each entry needs a string `class` and a positive integer `count`.

Use a `verl_omni.trainer.main_diffusion_v1` recipe that produces one decoded
image per sample. Replace its data paths and reward selection with these
overrides. Remove any existing `reward.custom_reward_function.path`,
`reward.reward_functions`, `reward.scorers.*`, and `reward.models.*`
overrides before adding the GenEval configuration below.

```bash
"data.train_files=$HOME/data/geneval/sd3/train.parquet" \
"data.val_files=$HOME/data/geneval/sd3/test.parquet" \
reward.reward_manager.name=MultiVisualRewardManager \
'+reward.scorers.geneval.path=pkg://verl_omni.utils.reward_score.geneval_http_scorer_client' \
'+reward.scorers.geneval.name=compute_score_geneval' \
'+reward.scorers.geneval.weight=1.0' \
'+reward.scorers.geneval.required=true' \
'+reward.scorers.geneval.kwargs.server_url=http://127.0.0.1:18085'
```

### Read the training metrics

With the scorer named `geneval`, V1 logs two batch means.

- `critic/reward/geneval/mean` averages the training reward (`score`).
  The server gives partial credit for counts, colors, and positions.
  The maximum is `1`. The score can be negative if the detector finds
  too many objects.
- `critic/reward/geneval/geneval_strict/mean` averages the per-image
  `reward/geneval/geneval_strict` values. A scored image earns `1` only
  if all counts match exactly and all color and position checks pass.
  Otherwise it earns `0`. This metric does not affect the training reward.

The client sends `only_strict=True`. The
[server's scoring function](https://github.com/yifan123/reward-server/blob/8245af22b75fe640950a880ad31fe702a5d9a014/reward_server/gen_eval.py)
uses only the `include` entries for both values. To report GenEval benchmark
accuracy, run the standard evaluation, which also checks `exclude` entries.

### Handle scoring failures

Keep `required=true` when GenEval is the only reward. A scoring failure
then stops training. With the default `required=false`, an ordinary scorer
failure contributes `0`, which can outrank a valid negative score in the
same prompt group. V1 reports these failures in
`critic/reward/geneval/errors/count`. A missing decoded image raises
`ArtifactContractError` and stops training even when the scorer is optional.

Set retry options under `reward.scorers.geneval.kwargs`. By default, each
attempt has a `timeout` of 120 seconds. For timeouts, `aiohttp` client errors,
and HTTP 5xx responses, the client retries twice (`max_retries=2`).
It waits 0.5 seconds (`retry_backoff`) before the first retry and doubles
the delay for each subsequent retry. The client rejects redirects, other
non-200 responses, and malformed or out-of-range scores without retrying.
