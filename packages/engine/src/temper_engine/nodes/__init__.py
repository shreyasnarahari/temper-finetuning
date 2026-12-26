"""One function per graph node. Each reads the ledger and returns a plain state update.

Only `propose_tasks`, `rollout`, `audit` and `persist` write to the ledger. Each can run twice.
"""
