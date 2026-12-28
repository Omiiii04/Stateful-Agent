# Docker container exit code 137

Exit code 137 commonly indicates that a process received SIGKILL (signal 9). In container environments, an out-of-memory kill is a frequent cause, but the exit code alone is not conclusive. Check container memory limits, host memory pressure, kernel OOM logs, and orchestrator termination details before attributing the failure to OOM.
