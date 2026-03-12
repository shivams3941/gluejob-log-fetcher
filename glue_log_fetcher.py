#!/usr/bin/env python3
"""
glue_log_fetcher.py
────────────────────────────────────────────────────────────────────────────
Fetch ALL CloudWatch logs for an AWS Glue job run and save to a .txt file.

SETUP
─────
1. Install dependencies:
      pip install boto3

2. Make sure AWS CLI is configured:
      aws configure        (or use an existing named profile)

USAGE
─────
# Fetch logs for the LATEST run of a job:
    python glue_log_fetcher.py --job MyGlueJob

# Fetch logs for a SPECIFIC run ID:
    python glue_log_fetcher.py --job MyGlueJob --run-id jr_abc123def456

# Use a named AWS profile:
    python glue_log_fetcher.py --job MyGlueJob --profile my-aws-profile

# Specify AWS region:
    python glue_log_fetcher.py --job MyGlueJob --region us-west-2

# Save to a custom output file:
    python glue_log_fetcher.py --job MyGlueJob --output my_logs.txt

# Fetch only error logs (stderr):
    python glue_log_fetcher.py --job MyGlueJob --stream error

# Fetch only output logs (stdout):
    python glue_log_fetcher.py --job MyGlueJob --stream output
"""

import argparse
import boto3
import sys
import os
from datetime import datetime, timezone


# ── CloudWatch log groups Glue writes to ──────────────────────────────────
LOG_GROUPS = {
    "output": "/aws-glue/jobs/output",   # stdout / print statements
    "error":  "/aws-glue/jobs/error",    # stderr / stack traces / Spark logs
}


def get_boto3_session(profile: str, region: str):
    """Create a boto3 session using a named CLI profile."""
    try:
        session = boto3.Session(profile_name=profile, region_name=region)
        sts = session.client("sts")
        identity = sts.get_caller_identity()
        print(f"  OK  Authenticated as: {identity['Arn']}")
        return session
    except Exception as e:
        print(f"\n  ERROR  AWS authentication failed: {e}")
        print("         Make sure your AWS CLI is configured: run 'aws configure'")
        sys.exit(1)


def get_latest_run_id(glue_client, job_name: str) -> dict:
    """Return metadata for the most recent Glue job run."""
    try:
        response = glue_client.get_job_runs(JobName=job_name, MaxResults=1)
        runs = response.get("JobRuns", [])
        if not runs:
            print(f"\n  ERROR  No runs found for Glue job: '{job_name}'")
            sys.exit(1)
        return runs[0]
    except glue_client.exceptions.EntityNotFoundException:
        print(f"\n  ERROR  Glue job not found: '{job_name}'")
        print("         Check the job name and your AWS region.")
        sys.exit(1)
    except Exception as e:
        print(f"\n  ERROR  Error fetching Glue job runs: {e}")
        sys.exit(1)


def get_run_metadata(glue_client, job_name: str, run_id: str) -> dict:
    """Return metadata for a specific Glue job run."""
    try:
        response = glue_client.get_job_run(JobName=job_name, RunId=run_id)
        return response["JobRun"]
    except Exception as e:
        print(f"\n  ERROR  Error fetching run metadata for {run_id}: {e}")
        sys.exit(1)


def fetch_log_events(logs_client, log_group: str, log_stream: str) -> list:
    """
    Fetch ALL log events from a CloudWatch log stream,
    handling pagination automatically.
    """
    events = []
    kwargs = {
        "logGroupName":  log_group,
        "logStreamName": log_stream,
        "startFromHead": True,
    }

    while True:
        try:
            response = logs_client.get_log_events(**kwargs)
        except logs_client.exceptions.ResourceNotFoundException:
            return []
        except Exception as e:
            print(f"  WARN  Could not fetch from {log_group}/{log_stream}: {e}")
            return []

        batch = response.get("events", [])
        events.extend(batch)

        next_token = response.get("nextForwardToken")
        if not batch or kwargs.get("nextToken") == next_token:
            break
        kwargs["nextToken"] = next_token

    return events


def format_timestamp(ms: int) -> str:
    """Convert a CloudWatch millisecond timestamp to a readable UTC string."""
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def format_duration(seconds: int) -> str:
    """Format seconds into a human-readable duration string."""
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}h {mins}m {secs}s"


def build_log_file(job_name: str, run_meta: dict, all_events: dict, output_path: str):
    """Write all fetched log events to a structured .txt file."""

    run_id      = run_meta.get("Id", "unknown")
    status      = run_meta.get("JobRunState", "UNKNOWN")
    started     = run_meta.get("StartedOn")
    completed   = run_meta.get("CompletedOn")
    duration    = run_meta.get("ExecutionTime", 0)
    error_msg   = run_meta.get("ErrorMessage", "")
    glue_ver    = run_meta.get("GlueVersion", "unknown")
    workers     = run_meta.get("NumberOfWorkers", "N/A")
    worker_type = run_meta.get("WorkerType", "N/A")

    started_str   = started.strftime("%Y-%m-%d %H:%M:%S UTC") if started else "N/A"
    completed_str = completed.strftime("%Y-%m-%d %H:%M:%S UTC") if completed else "N/A"

    total_lines = sum(len(v) for v in all_events.values())
    error_count = sum(
        1 for e in all_events.get("error", [])
        if any(kw in e["message"].upper() for kw in ["ERROR", "EXCEPTION", "TRACEBACK", "FAILED"])
    )

    SEP  = "=" * 80
    THIN = "-" * 80
    DASH = "\u2500" * 80

    lines = []

    # ── Header ───────────────────────────────────────────────────────────
    lines += [
        SEP,
        "  AWS GLUE JOB LOG EXPORT",
        f"  Generated : {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        SEP,
        "",
        "JOB DETAILS",
        THIN,
        f"  Job Name     : {job_name}",
        f"  Run ID       : {run_id}",
        f"  Status       : {status}",
        f"  Started      : {started_str}",
        f"  Completed    : {completed_str}",
        f"  Duration     : {format_duration(duration)}",
        f"  Glue Version : {glue_ver}",
        f"  Worker Type  : {worker_type}",
        f"  Workers      : {workers}",
        f"  Total Lines  : {total_lines:,}",
        f"  Error Lines  : {error_count:,}",
    ]

    if error_msg:
        lines += [
            "",
            "FAILURE REASON",
            THIN,
            f"  {error_msg}",
        ]

    lines += ["", SEP, ""]

    # ── Log sections ─────────────────────────────────────────────────────
    section_labels = {
        "output": "STDOUT  --  /aws-glue/jobs/output  (print statements, job progress)",
        "error":  "STDERR  --  /aws-glue/jobs/error   (errors, stack traces, Spark logs)",
    }

    for stream_key, events in all_events.items():
        label = section_labels.get(stream_key, stream_key.upper())
        lines += [
            DASH,
            f"  {label}",
            f"  {len(events):,} log events",
            DASH,
            "",
        ]

        if not events:
            lines += ["  (no log events found for this stream)", ""]
        else:
            for event in events:
                ts  = format_timestamp(event["timestamp"])
                msg = event["message"].rstrip("\n")
                lines.append(f"[{ts}]  {msg}")
            lines.append("")

    lines += [SEP, "  END OF LOG", SEP]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description="Fetch all CloudWatch logs for an AWS Glue job run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--job",     required=True,  help="Glue job name")
    parser.add_argument("--run-id",  default=None,   help="Specific job run ID (default: latest run)")
    parser.add_argument("--profile", default=None,   help="AWS CLI profile name (default: default profile)")
    parser.add_argument("--region",  default=None,   help="AWS region (default: profile default)")
    parser.add_argument("--output",  default=None,   help="Output .txt file path (default: auto-named)")
    parser.add_argument("--stream",  choices=["output", "error", "both"], default="both",
                        help="Which log stream to fetch (default: both)")
    args = parser.parse_args()

    print("\n===  Glue Log Fetcher  ============================================\n")

    # 1. Auth
    print("[ 1/4 ]  Authenticating with AWS...")
    session     = get_boto3_session(args.profile, args.region)
    glue_client = session.client("glue")
    logs_client = session.client("logs")

    # 2. Resolve run
    print(f"\n[ 2/4 ]  Resolving Glue job run for '{args.job}'...")
    if args.run_id:
        run_meta = get_run_metadata(glue_client, args.job, args.run_id)
        run_id   = args.run_id
    else:
        print("         No --run-id provided, fetching latest run...")
        run_meta = get_latest_run_id(glue_client, args.job)
        run_id   = run_meta["Id"]

    status   = run_meta.get("JobRunState", "UNKNOWN")
    duration = run_meta.get("ExecutionTime", 0)
    print(f"  OK  Run ID   : {run_id}")
    print(f"  OK  Status   : {status}")
    print(f"  OK  Duration : {format_duration(duration)}")

    # 3. Fetch logs
    print(f"\n[ 3/4 ]  Fetching CloudWatch logs...")
    streams_to_fetch = ["output", "error"] if args.stream == "both" else [args.stream]

    all_events = {}
    for stream_key in streams_to_fetch:
        log_group  = LOG_GROUPS[stream_key]
        log_stream = run_id
        print(f"         Fetching {log_group}/{log_stream}")
        events = fetch_log_events(logs_client, log_group, log_stream)
        all_events[stream_key] = events
        print(f"         {len(events):,} events retrieved")

    total = sum(len(v) for v in all_events.values())
    if total == 0:
        print("\n  WARN  No log events found. Possible reasons:")
        print("        - The job is still running (logs take 30-60s to appear)")
        print("        - The run ID does not match any log stream")
        print("        - CloudWatch log retention may have expired")

    # 4. Save
    print(f"\n[ 4/4 ]  Saving logs to file...")
    if args.output:
        output_path = args.output
    else:
        safe_job   = args.job.replace(" ", "_")
        safe_runid = run_id.replace(":", "-")
        output_path = f"{safe_job}__{safe_runid}__logs.txt"

    build_log_file(args.job, run_meta, all_events, output_path)
    abs_path = os.path.abspath(output_path)
    print(f"  OK  Saved to: {abs_path}")

    # Summary
    error_count = sum(
        1 for e in all_events.get("error", [])
        if any(kw in e["message"].upper() for kw in ["ERROR", "EXCEPTION", "TRACEBACK", "FAILED"])
    )
    print(f"\n===  Done  ========================================================")
    print(f"  Total log lines : {total:,}")
    print(f"  Error lines     : {error_count:,}")
    print(f"  Output file     : {abs_path}")
    print(f"===================================================================\n")


if __name__ == "__main__":
    main()