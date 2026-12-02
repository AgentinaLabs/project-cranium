# Structured Episode Trajectory Logging

**Status:** Implemented in the V1 working copy on 2026-12-01. Offline tests pass. GitHub publication is separate and has not been performed.

## Why a second record exists

`ExecutionTrace` is the low-level event timeline. `StateBuilder.history` is the abbreviated history supplied to the policy. Neither alone is a complete policy-training transition record. `EpisodeTrajectory` records the control loop as observation → policy decision → execution result → response/evaluation → resource change, one record per policy step.

## Data model

- `TrajectoryStep`: index, privacy-minimized observation summary, action, policy identity/version, names of decision-metadata keys, execution status, model-call configuration summary, response summary, evaluation summary, before/after resource state, elapsed step duration, error class and terminal marker.
- `EpisodeTrajectory` schema v2: trajectory/request identifiers, policy identity, start/completion timestamps, final gateway status, terminal reason code, successful response count, provider-attempt count, call/token budgets, request deadline, episode duration and ordered steps. Schema-v1 records remain readable for diagnostics but lack the attempt/budget provenance required by the reward-labelled dataset builder.
- `GatewayResponse.trajectory`: in-memory trajectory returned for every completed gateway request.
- `TrajectorySink`: protocol for optional completed-episode storage.
- `JsonlTrajectorySink`: append-only JSON Lines storage. On POSIX systems, files are created/enforced with owner-only permissions (`0600`). On Windows, the file inherits the parent directory's NTFS ACL; secure the containing directory and do not assume POSIX mode bits restrict access.

## Privacy boundary

The trajectory record deliberately excludes raw request prompts, generated response bodies, evaluator feedback text, stop-sequence values, and arbitrary policy metadata values. It retains response length, token usage, evaluation status/score and the names of metadata keys. Request IDs are retained for correlation; callers must not place personal information in them.

This privacy boundary applies to `EpisodeTrajectory` and the built-in JSONL sink. The separate in-memory `ExecutionTrace` is a diagnostic event log with its own existing redaction settings; it is not the persistent training-data format.

## Enable persistence

```python
from cranium import CraniumGateway, JsonlTrajectorySink, MockModelAdapter

gateway = CraniumGateway(
    adapter=MockModelAdapter(),
    trajectory_sink=JsonlTrajectorySink("artifacts/trajectories/episodes.jsonl"),
)
try:
    response = gateway.process(request)
    print(response.metadata["trajectory_persisted"])
finally:
    gateway.shutdown(wait=True)
```

Capture is always available in memory through `response.trajectory`. Persistence is opt-in. If the sink fails, the gateway preserves the model outcome and sets `trajectory_persisted` to `False` with an error class in response metadata.

The built-in sink serializes writes between threads and local processes on Windows and POSIX using a sidecar lock file. Secure the parent folder with appropriate NTFS ACLs on Windows. For distributed hosts or network filesystems, use a centralized queue or database. Consumers must inspect `schema_version`; the current writer emits schema v2.

## Explicit limitations

This is complete control-flow capture for the current gateway loop, not yet a validated reinforcement-learning dataset. A task reward has intentionally not been invented or added. Reward semantics, evaluator validity, observation sufficiency, provider-side timeout/cancellation/cost measurement, and multi-process trajectory storage require separate design and validation before real-task PPO training.

## Validation

- Implementation and authoring tests are included in the current working copy. The current implementation-first delivery has not been executed or tested, per the requested workflow.
- The previous trajectory-only snapshot passed its then-current suite; those historical results do not validate schema v2, process locking or the new dataset/export pipeline.
- POSIX file-mode enforcement applies on POSIX. On Windows, access control is inherited from the parent directory ACL and must be secured separately.
