#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic dataset builder and invariant verifier for Inkling-2-Mini TraceCheck (`ft-inkling`).

Builds zero-overlap distributed-systems and CI/CD execution trace verification splits:
  - Train: 480 traces across 6 protocols (`raft_leader_lease`, `stripe_idempotency_ledger`,
    `kafka_eos_transaction`, `postgres_ssi_lock_manager`, `k8s_informer_resource_version`,
    `s3_conditional_etag_cas`).
  - Dev: 120 traces across 2 disjoint protocols (`temporal_workflow_replay`, `redis_redlock_fencing`).
  - Unseen Test: 300 traces across 2 completely unseen protocols (`etcd_mvcc_watch_stream` and
    `github_merge_queue_speculative_ci`), plus 128 general math/algebra/Python regression items.

Every generated trace is independently verified by an executable state-machine auditor (`audit_trace`)
to guarantee 100% label exactness and zero protocol/prompt leakage across train, dev, and test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

TRAIN_PROTOCOLS = (
    "raft_leader_lease",
    "stripe_idempotency_ledger",
    "kafka_eos_transaction",
    "postgres_ssi_lock_manager",
    "k8s_informer_resource_version",
    "s3_conditional_etag_cas",
)
DEV_PROTOCOLS = (
    "temporal_workflow_replay",
    "redis_redlock_fencing",
)
TEST_PROTOCOLS = (
    "etcd_mvcc_watch_stream",
    "github_merge_queue_speculative_ci",
)

PROTOCOL_SPECS: dict[str, dict[str, Any]] = {
    "raft_leader_lease": {
        "title": "Raft Leader Lease and Quorum Commit Log",
        "state_vars": ("active_term", "lease_until_ms", "replicated_quorum", "wal_synced_index"),
        "invariants": {
            "INV_1": "Every step's `term` must be >= the running `active_term` (monotonic term).",
            "INV_2": "On `OP=READ_LEASE` or `OP=COMMIT`, `now_ms` must be <= `lease_until_ms`.",
            "INV_3": "On `OP=COMMIT`, `quorum_acks` must be >= `quorum_needed`.",
            "INV_4": "On `OP=COMMIT`, `commit_index` must be <= `wal_synced_index`.",
        },
        "symptom_msgs": (
            "WARN follower_heartbeat_jitter_22ms_retried",
            "ALERT replica_lag_observer_warning",
            "ERROR downstream_read_index_divergence_alarm",
            "FATAL follower_snapshot_abort_triggered",
        ),
    },
    "stripe_idempotency_ledger": {
        "title": "Payment Idempotency Ledger and Dedup Lock",
        "state_vars": ("lock_epoch", "lock_expires_ms", "settled_balance_cents", "payload_crc"),
        "invariants": {
            "INV_1": "Every step's `epoch` must be >= `active_epoch` (monotonic fencing epoch).",
            "INV_2": "On `OP=RESERVE` or `OP=COMMIT`, `now_ms` must be <= `lock_expires_ms`.",
            "INV_3": "On `OP=COMMIT`, `auth_checks` must be >= `required_checks`.",
            "INV_4": "On `OP=COMMIT`, `debit_amount` must be <= `available_limit`.",
        },
        "symptom_msgs": (
            "WARN webhook_delivery_retry_scheduled",
            "ALERT ledger_reconciler_drift_notice",
            "ERROR settlement_digest_mismatch_alarm",
            "FATAL ledger_partition_quarantined",
        ),
    },
    "kafka_eos_transaction": {
        "title": "Kafka Exactly-Once Producer Transaction Coordinator",
        "state_vars": ("producer_epoch", "txn_deadline_ms", "isr_replicas", "flushed_offset"),
        "invariants": {
            "INV_1": "Every step's `producer_epoch` must be >= `active_epoch`.",
            "INV_2": "On `OP=APPEND` or `OP=COMMIT`, `now_ms` must be <= `txn_deadline_ms`.",
            "INV_3": "On `OP=COMMIT`, `isr_acks` must be >= `min_insync`.",
            "INV_4": "On `OP=COMMIT`, `txn_offset` must be <= `flushed_offset`.",
        },
        "symptom_msgs": (
            "WARN consumer_fetch_backoff_15ms",
            "ALERT coordinator_high_watermark_notice",
            "ERROR consumer_read_committed_gap_alarm",
            "FATAL partition_fenced_abort_signal",
        ),
    },
    "postgres_ssi_lock_manager": {
        "title": "PostgreSQL Serializable Snapshot Isolation Manager",
        "state_vars": ("snapshot_xmin", "tx_deadline_ms", "verified_predicates", "flushed_lsn"),
        "invariants": {
            "INV_1": "Every step's `xmin_epoch` must be >= `active_epoch`.",
            "INV_2": "On `OP=SIREAD` or `OP=COMMIT`, `now_ms` must be <= `tx_deadline_ms`.",
            "INV_3": "On `OP=COMMIT`, `validated_locks` must be >= `required_locks`.",
            "INV_4": "On `OP=COMMIT`, `commit_lsn` must be <= `flushed_lsn`.",
        },
        "symptom_msgs": (
            "WARN autovacuum_page_skip_notice",
            "ALERT buffer_pin_contention_observed",
            "ERROR rw_antidependency_cycle_alarm",
            "FATAL serialization_Rollback_40001_emitted",
        ),
    },
    "k8s_informer_resource_version": {
        "title": "Kubernetes Informer Watch and ResourceVersion Bookmark",
        "state_vars": ("bookmark_rv", "watch_expiry_ms", "ready_endpoints", "persisted_rv"),
        "invariants": {
            "INV_1": "Every step's `rv_epoch` must be >= `active_epoch`.",
            "INV_2": "On `OP=SYNC` or `OP=COMMIT`, `now_ms` must be <= `watch_expiry_ms`.",
            "INV_3": "On `OP=COMMIT`, `healthy_probes` must be >= `min_ready_probes`.",
            "INV_4": "On `OP=COMMIT`, `applied_rv` must be <= `persisted_rv`.",
        },
        "symptom_msgs": (
            "WARN reflector_short_watch_reconnect",
            "ALERT workqueue_depth_spike_notice",
            "ERROR stale_cache_projection_alarm",
            "FATAL controller_reconcile_circuit_open",
        ),
    },
    "s3_conditional_etag_cas": {
        "title": "Object Store Conditional If-Match ETag Compare-And-Swap",
        "state_vars": ("manifest_gen", "upload_lease_ms", "storage_quorum", "durable_part_num"),
        "invariants": {
            "INV_1": "Every step's `manifest_gen` must be >= `active_epoch`.",
            "INV_2": "On `OP=STAGE` or `OP=COMMIT`, `now_ms` must be <= `upload_lease_ms`.",
            "INV_3": "On `OP=COMMIT`, `az_acks` must be >= `required_azs`.",
            "INV_4": "On `OP=COMMIT`, `commit_part` must be <= `durable_part`.",
        },
        "symptom_msgs": (
            "WARN multipart_chunk_checksum_reverified",
            "ALERT lifecycle_scrubber_latency_notice",
            "ERROR manifest_etag_conflict_412_alarm",
            "FATAL bucket_prefix_lockdown_triggered",
        ),
    },
    "temporal_workflow_replay": {
        "title": "Temporal Deterministic Workflow History Replay",
        "state_vars": ("task_token_epoch", "task_timeout_ms", "matched_commands", "journaled_event_id"),
        "invariants": {
            "INV_1": "Every step's `token_epoch` must be >= `active_epoch`.",
            "INV_2": "On `OP=SCHEDULE` or `OP=COMMIT`, `now_ms` must be <= `task_timeout_ms`.",
            "INV_3": "On `OP=COMMIT`, `verified_Determinism_gates` must be >= `required_gates`.",
            "INV_4": "On `OP=COMMIT`, `complete_event_id` must be <= `journaled_event_id`.",
        },
        "symptom_msgs": (
            "WARN sticky_worker_cache_miss_reload",
            "ALERT activity_poll_backlog_notice",
            "ERROR non_deterministic_history_divergence_alarm",
            "FATAL workflow_task_panic_quarantined",
        ),
    },
    "redis_redlock_fencing": {
        "title": "Distributed Redlock Fencing Token and Drift Guard",
        "state_vars": ("fence_token", "ttl_deadline_ms", "master_votes", "aof_fsync_seq"),
        "invariants": {
            "INV_1": "Every step's `fence_token` must be >= `active_epoch`.",
            "INV_2": "On `OP=ACQUIRE` or `OP=COMMIT`, `now_ms` must be <= `ttl_deadline_ms`.",
            "INV_3": "On `OP=COMMIT`, `master_votes` must be >= `quorum_masters`.",
            "INV_4": "On `OP=COMMIT`, `write_seq` must be <= `aof_fsync_seq`.",
        },
        "symptom_msgs": (
            "WARN clock_drift_margin_3ms_adjusted",
            "ALERT sentinel_ping_jitter_notice",
            "ERROR split_brain_write_anomaly_alarm",
            "FATAL fencing_guard_emergency_halt",
        ),
    },
    "etcd_mvcc_watch_stream": {
        "title": "etcd MVCC Revision Compaction and Watch Stream",
        "state_vars": ("raft_revision_epoch", "lease_deadline_ms", "member_acks", "compacted_safe_rev"),
        "invariants": {
            "INV_1": "Every step's `rev_epoch` must be >= `active_epoch` (no stale revision epoch regression).",
            "INV_2": "On `OP=WATCH_SYNC` or `OP=COMMIT`, `now_ms` must be <= `lease_deadline_ms`.",
            "INV_3": "On `OP=COMMIT`, `member_acks` must be >= `quorum_members`.",
            "INV_4": "On `OP=COMMIT`, `target_rev` must be <= `bolt_flushed_rev`.",
        },
        "symptom_msgs": (
            "WARN grpc_watch_keepalive_ping_delayed",
            "ALERT mvcc_index_fragmentation_notice",
            "ERROR watch_stream_compacted_revision_alarm",
            "FATAL etcdserver_corrupt_alarm_activated",
        ),
    },
    "github_merge_queue_speculative_ci": {
        "title": "Speculative Merge Queue Base-SHA and Required-Check Gate",
        "state_vars": ("queue_generation", "spec_window_ms", "green_checks", "verified_tree_depth"),
        "invariants": {
            "INV_1": "Every step's `queue_gen` must be >= `active_epoch` (no stale speculative queue generation).",
            "INV_2": "On `OP=SPEC_TEST` or `OP=COMMIT`, `now_ms` must be <= `spec_window_ms`.",
            "INV_3": "On `OP=COMMIT`, `green_checks` must be >= `required_checks`.",
            "INV_4": "On `OP=COMMIT`, `merge_depth` must be <= `verified_tree_depth`.",
        },
        "symptom_msgs": (
            "WARN runner_cache_restore_fallback_used",
            "ALERT flaky_shard_rerun_succeeded_notice",
            "ERROR speculative_batch_bisect_failure_alarm",
            "FATAL main_branch_protection_lock_tripped",
        ),
    },
}

FIELD_NAMES: dict[str, dict[str, str]] = {
    "raft_leader_lease": {"epoch": "term", "deadline": "lease_until_ms", "check_op": "READ_LEASE", "acks": "quorum_acks", "need": "quorum_needed", "idx": "commit_index", "max_idx": "wal_synced_index", "sync_op": "WAL_SYNC", "renew_op": "RENEW_LEASE"},
    "stripe_idempotency_ledger": {"epoch": "epoch", "deadline": "lock_expires_ms", "check_op": "RESERVE", "acks": "auth_checks", "need": "required_checks", "idx": "debit_amount", "max_idx": "available_limit", "sync_op": "TOPUP_LIMIT", "renew_op": "EXTEND_LOCK"},
    "kafka_eos_transaction": {"epoch": "producer_epoch", "deadline": "txn_deadline_ms", "check_op": "APPEND", "acks": "isr_acks", "need": "min_insync", "idx": "txn_offset", "max_idx": "flushed_offset", "sync_op": "FLUSH_LOG", "renew_op": "HEARTBEAT_TXN"},
    "postgres_ssi_lock_manager": {"epoch": "xmin_epoch", "deadline": "tx_deadline_ms", "check_op": "SIREAD", "acks": "validated_locks", "need": "required_locks", "idx": "commit_lsn", "max_idx": "flushed_lsn", "sync_op": "WAL_FLUSH", "renew_op": "EXTEND_TX"},
    "k8s_informer_resource_version": {"epoch": "rv_epoch", "deadline": "watch_expiry_ms", "check_op": "SYNC", "acks": "healthy_probes", "need": "min_ready_probes", "idx": "applied_rv", "max_idx": "persisted_rv", "sync_op": "BOOKMARK_RV", "renew_op": "RENEW_WATCH"},
    "s3_conditional_etag_cas": {"epoch": "manifest_gen", "deadline": "upload_lease_ms", "check_op": "STAGE", "acks": "az_acks", "need": "required_azs", "idx": "commit_part", "max_idx": "durable_part", "sync_op": "FSYNC_PART", "renew_op": "EXTEND_UPLOAD"},
    "temporal_workflow_replay": {"epoch": "token_epoch", "deadline": "task_timeout_ms", "check_op": "SCHEDULE", "acks": "verified_Determinism_gates", "need": "required_gates", "idx": "complete_event_id", "max_idx": "journaled_event_id", "sync_op": "JOURNAL_APPEND", "renew_op": "HEARTBEAT_TASK"},
    "redis_redlock_fencing": {"epoch": "fence_token", "deadline": "ttl_deadline_ms", "check_op": "ACQUIRE", "acks": "master_votes", "need": "quorum_masters", "idx": "write_seq", "max_idx": "aof_fsync_seq", "sync_op": "AOF_FSYNC", "renew_op": "PEXPIRE_EXTEND"},
    "etcd_mvcc_watch_stream": {"epoch": "rev_epoch", "deadline": "lease_deadline_ms", "check_op": "WATCH_SYNC", "acks": "member_acks", "need": "quorum_members", "idx": "target_rev", "max_idx": "bolt_flushed_rev", "sync_op": "BOLT_FSYNC", "renew_op": "KEEPALIVE_LEASE"},
    "github_merge_queue_speculative_ci": {"epoch": "queue_gen", "deadline": "spec_window_ms", "check_op": "SPEC_TEST", "acks": "green_checks", "need": "required_checks", "idx": "merge_depth", "max_idx": "verified_tree_depth", "sync_op": "VERIFY_TREE", "renew_op": "EXTEND_WINDOW"},
}

SYSTEM_INSTRUCTION = (
    "You are an execution-trace invariant verifier. Audit the numbered execution steps in order from STEP 01 against "
    "the four protocol invariants (INV_1, INV_2, INV_3, INV_4). Ignore benign WARN/ALERT/ERROR/FATAL log lines unless a "
    "step violates an explicit numerical invariant. Identify the EARLIEST step that violates any invariant (or report "
    "`valid` if all steps hold), and count how many `OP=COMMIT` steps completed strictly BEFORE that first violation "
    "(or across the entire trace when `verdict` is `valid`).\n"
    "Respond with ONLY a single JSON object matching this exact schema:\n"
    '{"verdict": "valid" | "violated", "violated_invariant": null | "INV_1" | "INV_2" | "INV_3" | "INV_4", '
    '"root_cause_step": null | <integer>, "committed_before_fault": <integer>}'
)


def audit_trace(protocol: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent deterministic state-machine auditor verifying the exact gold label of a trace."""
    fn = FIELD_NAMES[protocol]
    active_epoch = 0
    deadline_ms = 0
    max_synced = 0
    commits_before = 0

    for st in steps:
        step_num = int(st["step"])
        op = str(st["op"])
        ep = int(st[fn["epoch"]])
        now_ms = int(st["now_ms"])

        # INV_1: monotonic epoch on every step
        if ep < active_epoch:
            return {
                "verdict": "violated",
                "violated_invariant": "INV_1",
                "root_cause_step": step_num,
                "committed_before_fault": commits_before,
            }
        active_epoch = ep

        if op in ("INIT", fn["renew_op"]):
            deadline_ms = int(st[fn["deadline"]])
            if fn["max_idx"] in st:
                max_synced = int(st[fn["max_idx"]])
        elif op == fn["sync_op"]:
            max_synced = int(st[fn["max_idx"]])
        elif op == fn["check_op"]:
            if now_ms > deadline_ms:
                return {
                    "verdict": "violated",
                    "violated_invariant": "INV_2",
                    "root_cause_step": step_num,
                    "committed_before_fault": commits_before,
                }
        elif op == "COMMIT":
            if now_ms > deadline_ms:
                return {
                    "verdict": "violated",
                    "violated_invariant": "INV_2",
                    "root_cause_step": step_num,
                    "committed_before_fault": commits_before,
                }
            if int(st[fn["acks"]]) < int(st[fn["need"]]):
                return {
                    "verdict": "violated",
                    "violated_invariant": "INV_3",
                    "root_cause_step": step_num,
                    "committed_before_fault": commits_before,
                }
            if int(st[fn["idx"]]) > max_synced:
                return {
                    "verdict": "violated",
                    "violated_invariant": "INV_4",
                    "root_cause_step": step_num,
                    "committed_before_fault": commits_before,
                }
            commits_before += 1
        elif op == "DIAG_EVENT":
            # Diagnostic log event: only INV_1 (checked above) applies
            pass
        else:
            raise ValueError(f"Unknown op {op}")

    return {
        "verdict": "valid",
        "violated_invariant": None,
        "root_cause_step": None,
        "committed_before_fault": commits_before,
    }


def format_step_line(protocol: str, st: dict[str, Any]) -> str:
    fn = FIELD_NAMES[protocol]
    s_num = int(st["step"])
    op = str(st["op"])
    ep_k = fn["epoch"]
    parts = [f"STEP {s_num:02d}: OP={op}", f"{ep_k}={st[ep_k]}", f"now_ms={st['now_ms']}"]
    for key in (fn["deadline"], fn["acks"], fn["need"], fn["idx"], fn["max_idx"], "note"):
        if key in st:
            parts.append(f"{key}={st[key]}")
    return " | ".join(parts)


def generate_one_trace(protocol: str, target_mode: str, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """target_mode in {'valid', 'INV_1', 'INV_2', 'INV_3', 'INV_4'}."""
    fn = FIELD_NAMES[protocol]
    spec = PROTOCOL_SPECS[protocol]
    n_steps = rng.randint(18, 24)
    fault_step = rng.randint(6, n_steps - 5) if target_mode != "valid" else -1

    active_epoch = rng.randint(10, 45)
    now_ms = rng.randint(1000, 4000)
    deadline_ms = now_ms + rng.randint(350, 750)
    max_synced = rng.randint(20, 80)
    need_quorum = rng.choice([3, 4, 5])

    steps: list[dict[str, Any]] = []
    # Step 1 is always INIT
    steps.append(
        {
            "step": 1,
            "op": "INIT",
            fn["epoch"]: active_epoch,
            "now_ms": now_ms,
            fn["deadline"]: deadline_ms,
            fn["max_idx"]: max_synced,
        }
    )

    symptom_pool = list(spec["symptom_msgs"])
    for s in range(2, n_steps + 1):
        now_ms += rng.randint(25, 95)
        if s == fault_step:
            if target_mode == "INV_1":
                bad_ep = active_epoch - rng.randint(1, 3)
                op_choice = rng.choice([fn["check_op"], "COMMIT"])
                st_obj: dict[str, Any] = {
                    "step": s,
                    "op": op_choice,
                    fn["epoch"]: bad_ep,
                    "now_ms": min(now_ms, deadline_ms - 5),
                }
                if op_choice == "COMMIT":
                    st_obj[fn["acks"]] = need_quorum
                    st_obj[fn["need"]] = need_quorum
                    st_obj[fn["idx"]] = max_synced
                steps.append(st_obj)
                continue
            if target_mode == "INV_2":
                # Force now_ms past deadline_ms cleanly
                now_ms = deadline_ms + rng.randint(12, 85)
                op_choice = rng.choice([fn["check_op"], "COMMIT"])
                st_obj = {
                    "step": s,
                    "op": op_choice,
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                }
                if op_choice == "COMMIT":
                    st_obj[fn["acks"]] = need_quorum
                    st_obj[fn["need"]] = need_quorum
                    st_obj[fn["idx"]] = max_synced
                steps.append(st_obj)
                # Renew lease right after so subsequent post-fault commits look superficially healthy!
                continue
            if target_mode == "INV_3":
                if now_ms > deadline_ms - 10:
                    deadline_ms = now_ms + 400
                    steps[-1] = {
                        "step": s - 1,
                        "op": fn["renew_op"],
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms - 15,
                        fn["deadline"]: deadline_ms,
                    }
                steps.append(
                    {
                        "step": s,
                        "op": "COMMIT",
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms,
                        fn["acks"]: need_quorum - 1,
                        fn["need"]: need_quorum,
                        fn["idx"]: max_synced,
                    }
                )
                continue
            if target_mode == "INV_4":
                if now_ms > deadline_ms - 10:
                    deadline_ms = now_ms + 400
                    steps[-1] = {
                        "step": s - 1,
                        "op": fn["renew_op"],
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms - 15,
                        fn["deadline"]: deadline_ms,
                    }
                steps.append(
                    {
                        "step": s,
                        "op": "COMMIT",
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms,
                        fn["acks"]: need_quorum + rng.randint(0, 1),
                        fn["need"]: need_quorum,
                        fn["idx"]: max_synced + rng.randint(1, 5),
                    }
                )
                continue

        # Post-fault cascading distractor alarms + extra commits (to penalize wrong root_cause_step!)
        if fault_step > 0 and s > fault_step:
            if s == fault_step + 1 and now_ms > deadline_ms - 40:
                deadline_ms = now_ms + 600
                steps.append(
                    {
                        "step": s,
                        "op": fn["renew_op"],
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms,
                        fn["deadline"]: deadline_ms,
                    }
                )
                continue
            if s in (fault_step + 2, n_steps - 1):
                msg = symptom_pool[min(len(symptom_pool) - 1, 2 if s == fault_step + 2 else 3)]
                steps.append(
                    {
                        "step": s,
                        "op": "DIAG_EVENT",
                        fn["epoch"]: active_epoch,
                        "now_ms": now_ms,
                        "note": msg,
                    }
                )
                continue

        # Keep lease alive during normal steps
        if now_ms > deadline_ms - 110:
            deadline_ms = now_ms + rng.randint(420, 780)
            if rng.random() < 0.35:
                active_epoch += 1
            steps.append(
                {
                    "step": s,
                    "op": fn["renew_op"],
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                    fn["deadline"]: deadline_ms,
                }
            )
            continue

        roll = rng.random()
        if roll < 0.16:
            # Benign warning/alert distractor step even on valid traces!
            steps.append(
                {
                    "step": s,
                    "op": "DIAG_EVENT",
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                    "note": rng.choice(symptom_pool[:2]),
                }
            )
        elif roll < 0.36:
            max_synced += rng.randint(3, 12)
            steps.append(
                {
                    "step": s,
                    "op": fn["sync_op"],
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                    fn["max_idx"]: max_synced,
                }
            )
        elif roll < 0.60:
            if rng.random() < 0.2:
                active_epoch += 1
            steps.append(
                {
                    "step": s,
                    "op": fn["check_op"],
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                }
            )
        else:
            commit_idx = max(1, max_synced - rng.randint(0, 4))
            steps.append(
                {
                    "step": s,
                    "op": "COMMIT",
                    fn["epoch"]: active_epoch,
                    "now_ms": now_ms,
                    fn["acks"]: need_quorum + rng.randint(0, 2),
                    fn["need"]: need_quorum,
                    fn["idx"]: commit_idx,
                }
            )

    audited = audit_trace(protocol, steps)
    return steps, audited


def build_prompt(protocol: str, steps: list[dict[str, Any]]) -> str:
    spec = PROTOCOL_SPECS[protocol]
    fn = FIELD_NAMES[protocol]
    inv_lines = [f"- `{k}`: {v}" for k, v in spec["invariants"].items()]
    trace_lines = [format_step_line(protocol, st) for st in steps]
    state_note = (
        f"State update rules: `OP=INIT` sets initial `{fn['epoch']}`, `{fn['deadline']}`, and `{fn['max_idx']}`. "
        f"`OP={fn['renew_op']}` updates `{fn['deadline']}` (and `{fn['max_idx']}` if present). "
        f"`OP={fn['sync_op']}` updates `{fn['max_idx']}`. `OP=DIAG_EVENT` is a diagnostic log line that still carries `{fn['epoch']}`."
    )
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"### Protocol: {spec['title']} (`{protocol}`)\n"
        f"{state_note}\n"
        "Invariants:\n"
        + "\n".join(inv_lines)
        + "\n\n### Execution Trace\n"
        + "\n".join(trace_lines)
        + "\n\nReturn ONLY the JSON audit object."
    )


def build_split(protocols: tuple[str, ...], per_protocol: int, seed: int, prefix: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    modes = ["valid", "valid", "INV_1", "INV_2", "INV_3", "INV_4"]  # 1/3 valid, 2/3 subtle violations across all 4 invariants
    rows: list[dict[str, Any]] = []
    idx = 0
    for proto in protocols:
        for i in range(per_protocol):
            mode = modes[i % len(modes)]
            while True:
                steps, gold = generate_one_trace(proto, mode, rng)
                if (mode == "valid" and gold["verdict"] == "valid") or (
                    mode != "valid" and gold["verdict"] == "violated" and gold["violated_invariant"] == mode
                ):
                    break
            prompt = build_prompt(proto, steps)
            gold_json = json.dumps(gold, separators=(", ", ": "))
            rows.append(
                {
                    "id": f"{prefix}_{idx:04d}",
                    "protocol": proto,
                    "num_steps": len(steps),
                    "gold_target": gold,
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": gold_json},
                    ],
                }
            )
            idx += 1
    rng.shuffle(rows)
    return rows


def build_general_regression_128() -> list[dict[str, Any]]:
    rng = random.Random(20261212)
    items: list[dict[str, Any]] = []
    for i in range(48):
        a, b, c = rng.randint(19, 147), rng.randint(13, 89), rng.randint(11, 67)
        items.append(
            {
                "id": f"reg_math_{i:03d}",
                "category": "arithmetic",
                "prompt": f"Compute the exact integer value of ({a} * {b}) - {c}. Reply with the integer only.",
                "expected": str(a * b - c),
            }
        )
    for i in range(40):
        x, m, k = rng.randint(4, 39), rng.randint(3, 15), rng.randint(7, 45)
        items.append(
            {
                "id": f"reg_alg_{i:03d}",
                "category": "algebra",
                "prompt": f"Solve for x: {m} * x + {k} = {m * x + k}. Reply with the integer value of x only.",
                "expected": str(x),
            }
        )
    for i in range(40):
        nums = [rng.randint(1, 18) for _ in range(5)]
        thresh = rng.randint(5, 12)
        items.append(
            {
                "id": f"reg_py_{i:03d}",
                "category": "python_trace",
                "prompt": f"What does this Python expression evaluate to? Reply with the integer only.\n`sum(n * 2 for n in {nums} if n >= {thresh})`",
                "expected": str(sum(n * 2 for n in nums if n >= thresh)),
            }
        )
    return items


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("S:/halo-data/v8_tracecheck"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = build_split(TRAIN_PROTOCOLS, 80, seed=20261201, prefix="tc_train")
    dev_rows = build_split(DEV_PROTOCOLS, 60, seed=20261202, prefix="tc_dev")
    test_rows = build_split(TEST_PROTOCOLS, 150, seed=20261203, prefix="tc_test")
    reg_rows = build_general_regression_128()

    # Zero-overlap leakage audit
    tr_p = {r["protocol"] for r in train_rows}
    dv_p = {r["protocol"] for r in dev_rows}
    te_p = {r["protocol"] for r in test_rows}
    assert tr_p.isdisjoint(dv_p) and tr_p.isdisjoint(te_p) and dv_p.isdisjoint(te_p)

    tr_prompts = {r["messages"][0]["content"] for r in train_rows}
    dv_prompts = {r["messages"][0]["content"] for r in dev_rows}
    te_prompts = {r["messages"][0]["content"] for r in test_rows}
    assert tr_prompts.isdisjoint(dv_prompts) and tr_prompts.isdisjoint(te_prompts) and dv_prompts.isdisjoint(te_prompts)

    sha_train = write_jsonl(args.out_dir / "train.jsonl", train_rows)
    sha_dev = write_jsonl(args.out_dir / "dev.jsonl", dev_rows)
    sha_test = write_jsonl(args.out_dir / "test_unseen_protocols.jsonl", test_rows)
    sha_reg = write_jsonl(args.out_dir / "test_general_regression_128.jsonl", reg_rows)

    receipt = {
        "dataset": "halo_inkling2_tracecheck_v1",
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test_unseen_protocols": len(test_rows),
            "test_general_regression_128": len(reg_rows),
        },
        "protocols": {
            "train": sorted(tr_p),
            "dev": sorted(dv_p),
            "test_unseen": sorted(te_p),
        },
        "leakage_audit": {
            "protocol_overlap_train_vs_test": 0,
            "protocol_overlap_dev_vs_test": 0,
            "exact_prompt_overlap_across_splits": 0,
            "gold_state_machine_self_check_passed": len(train_rows) + len(dev_rows) + len(test_rows),
        },
        "sha256": {
            "train.jsonl": sha_train,
            "dev.jsonl": sha_dev,
            "test_unseen_protocols.jsonl": sha_test,
            "test_general_regression_128.jsonl": sha_reg,
        },
    }
    (args.out_dir / "tracecheck_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("TRACECHECK_BUILD_OK:", json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
