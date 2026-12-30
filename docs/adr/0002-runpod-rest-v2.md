# 0002 · RunPod REST v2

2026-12-26 · Accepted · Affects `providers/runpod.py` and every plan that mentions REST v1

## Finding

The source plan calls `https://rest.runpod.io/v1`. RunPod's documentation says v1 was to be retired on
2026-11-15 and is "no longer available". The host did not answer on 2026-12-26. The replacement is
`https://api.runpod.io/v2`. The adapter follows its OpenAPI document (version 2.0.0).

## What changes

- **A pod takes one GPU type.** The L40S, RTX 6000 Ada, L40 order is now a loop in our code. RunPod
  answers 400 both for missing capacity and for a broken request, so if every type fails the last
  message is shown.
- **`Idempotency-Key` makes creation safe to repeat.** The key is the attempt ID plus the GPU's
  position in the list. After a lost reply the adapter looks for the pod by name, then repeats the
  same request with the same key. It never goes back to an earlier GPU type, because the key does not
  cover that one and a second pod could be placed.
- **`stopAt` is enforced by RunPod.** It is set to the end of the reserved time, so a hung entrypoint
  cannot keep billing.
- **`restarts.policy: NEVER`** stops the pod when the entrypoint exits, and keeps its exit code.

## Self-stop

The plan has the entrypoint stop its own pod through the API. That would kill the entrypoint and record
143 in place of the real exit code. The entrypoint instead moves `stopAt` to two minutes ahead and then
exits. It falls back to a direct stop if that request is refused.

## Not yet verified

No live pod has been created. Check that the pod-scoped key may change `stopAt`, and that
`restarts.lastExitCode` carries codes 75 to 79.
