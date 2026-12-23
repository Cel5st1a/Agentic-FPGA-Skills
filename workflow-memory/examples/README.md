# Workflow Memory Examples (Excluded from Public Snapshot)

Local machine-specific `workflow-memory/examples/*.json` records from development
and paper experiments contain host-local `run_dir` paths and environment metadata,
and are intentionally excluded from this public repository snapshot.

To populate local workflow memory after a finalized live-board run, use:

```powershell
python workflow-memory/scripts/record_workflow.py --run <finalized-run-dir>
```
