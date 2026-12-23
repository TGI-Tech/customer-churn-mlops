"""Break the API on purpose and measure how long users are affected.

Usage: python scripts/recovery_test.py --context kind-kind --rto 60
The context is required, so the test can never hit the wrong cluster.
"""

import argparse
import json
import subprocess
import sys
import time

# Runs inside the cluster: calls the API every 0.1 second and prints the result.
PROBE = """
import time, urllib.request
end = time.time() + 45
while time.time() < end:
    now = time.time()
    try:
        ok = urllib.request.urlopen('http://churn-api/health', timeout=1).status == 200
    except Exception:
        ok = False
    print(now, int(ok), flush=True)
    time.sleep(0.1)
"""


def run_scenario(kubectl, name, pods_to_delete):
    probe = f"probe-{name}"
    overrides = {"spec": {"automountServiceAccountToken": False}}
    kubectl("run", probe, "--image=customer-churn:local", "--image-pull-policy=IfNotPresent",
            "--restart=Never", f"--overrides={json.dumps(overrides)}",
            "--command", "--", "python", "-c", PROBE)
    try:
        kubectl("wait", "--for=condition=Ready", f"pod/{probe}", "--timeout=60s")
        time.sleep(5)
        pods = kubectl("get", "pods", "-l", "app=churn-api", "-o", "name").split()
        kubectl("delete", *pods[:pods_to_delete], "--grace-period=0", "--force")
        kubectl("wait", "--for=jsonpath={.status.phase}=Succeeded", f"pod/{probe}", "--timeout=90s")
        rows = [line.split() for line in kubectl("logs", probe).splitlines()]
    finally:
        kubectl("delete", "pod", probe, "--ignore-not-found", "--now")
        kubectl("rollout", "status", "deployment/churn-api", "--timeout=90s")

    if not rows or rows[-1][1] != "1":
        raise SystemExit(f"{name}: the API did not recover during the test")
    failed = [i for i, (_, ok) in enumerate(rows) if ok == "0"]
    # From the first failed call to the first good call after the last failure.
    down = float(rows[failed[-1] + 1][0]) - float(rows[failed[0]][0]) if failed else 0.0
    return {"scenario": name, "calls": len(rows), "failed": len(failed), "seconds_down": round(down, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True, help="Kubernetes context to test")
    parser.add_argument("--rto", type=float, default=60, help="Longest accepted outage in seconds")
    args = parser.parse_args()

    def kubectl(*words):
        command = ["kubectl", "--context", args.context, *words]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(f"kubectl {words[0]} failed: {result.stderr.strip()}")
        return result.stdout

    results = [run_scenario(kubectl, "one-copy-lost", 1), run_scenario(kubectl, "all-copies-lost", 2)]
    for result in results:
        print(json.dumps(result))
    if max(r["seconds_down"] for r in results) > args.rto:
        sys.exit(f"Recovery took longer than the {args.rto:g} second objective")
    print(f"Recovery objective of {args.rto:g} seconds met")


if __name__ == "__main__":
    main()
