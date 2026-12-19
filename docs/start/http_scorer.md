(http_scorer)=
# Using an External HTTP Scorer Service

Last updated: 12/15/2026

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

`verl_omni.utils.reward_score.geneval_http_scorer_client.compute_score_geneval`
scores images with the detector-based GenEval server from
[yifan123/reward-server](https://github.com/yifan123/reward-server), the server
Flow-GRPO trains GenEval against. Mask2Former counts the objects and checks their
positions, and CLIP checks their colors. The client speaks that server's own
protocol rather than the one above: each request carries one JPEG image, that
row's GenEval metadata, and `only_strict=True`. It passes the server's values
through unchanged, so rewards match Flow-GRPO's.

The scorer returns two values per image:

- `score`, the partial score Flow-GRPO trains on. It averages one count check per
  requested object, plus a color or position check where the prompt asks for one,
  so an image that gets part of the prompt right still earns part of the reward.
  It is at most 1 and turns negative when the detector finds far more objects
  than requested.
- `geneval_strict`, 1 when the whole prompt is satisfied and 0 otherwise. It is
  logged as the `reward/geneval/geneval_strict` metric and does not enter the
  reward.

### Starting the GenEval server

The server needs its own environment: Python 3.10, PyTorch 2.1.2 with CUDA 12.1,
`mmcv-full` 1.x and MMDetection 2.x, none of which fit the training environment.
Install it as the reward-server README describes, download the Mask2Former
checkpoint, and set `MY_CONFIG_PATH` and `MY_CKPT_PATH` in
`reward_server/gen_eval.py`. When you build `mmcv-full` from source, list your
GPUs' architectures in `TORCH_CUDA_ARCH_LIST` (for example `9.0` for H100);
otherwise the detector fails with "no kernel image is available".

Before you start the server, set `NUM_DEVICES` in the bundled `gunicorn.conf.py`
to the number of GPUs the server may use. It ships as `8`, which needs eight
GPUs, so set `NUM_DEVICES = 1` on a single GPU. The server starts one
synchronous worker per GPU, and each worker answers one request at a time.
Worker `i` runs on GPU `i`, because the file sets each worker's
`CUDA_VISIBLE_DEVICES` itself, overriding any value you export. Then start the
server from the reward-server directory:

```bash
gunicorn "app_geneval:create_app()"
```

The same file serves on `127.0.0.1:18085`. To score from another machine,
forward that port over SSH (`ssh -L 18085:127.0.0.1:18085 <server-host>`), or
change `bind` to `0.0.0.0` only on a network you fully control: the client
unpickles the server's replies. The client sends one image per request, so
concurrent requests queue at the server's workers. The server's GPU memory is
outside VeRL-Omni's sleep/wake management, so leave room for it on any GPU it
shares with training.

### Configuring the GenEval scorer

Prepare the prompts with `examples/flowgrpo_trainer/data_process/sd3_geneval.py`.
It keeps each row's GenEval metadata as a JSON string in
`reward_model.ground_truth`, which the scorer validates and forwards to the
server. Then select the scorer:

```bash
python3 -m verl_omni.trainer.main_diffusion_v1 \
    ...
    reward.reward_manager.name=MultiVisualRewardManager \
    '+reward.scorers.geneval.path=pkg://verl_omni.utils.reward_score.geneval_http_scorer_client' \
    '+reward.scorers.geneval.name=compute_score_geneval' \
    '+reward.scorers.geneval.weight=1.0' \
    '+reward.scorers.geneval.required=true' \
    '+reward.scorers.geneval.kwargs.server_url=http://127.0.0.1:18085' \
    ...
```

`timeout` (default `120` seconds per attempt), `max_retries` (default `2`) and
`retry_backoff` (default `0.5` seconds, doubled after each failed attempt) also
go under `kwargs`. The client retries timeouts, connection errors and HTTP 5xx
responses, and fails at once on redirects, other HTTP errors and malformed or
out-of-range replies. Invalid metadata raises `ValueError` before any request
is sent.

The example sets `required=true`, so a scoring failure stops training instead
of counting as a score of `0`. Leave `required` unset (`false`) only when you
deliberately combine GenEval with other scorers: a failure then counts as a
GenEval score of `0`, which can outrank valid negative GenEval scores in the
same prompt group and so reward the failed rollout. A missing decoded image
stops training even with `required` unset: it raises `ArtifactContractError`,
which the reward manager always re-raises.

The client unpickles the server's reply, and unpickling can run code, so point
`server_url` only at a server you run, reached over loopback, a network you
fully control, or an authenticated tunnel such as SSH.
