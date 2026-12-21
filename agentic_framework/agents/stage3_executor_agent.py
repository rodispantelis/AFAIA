import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from base_agent import AgentMessage, BaseAgent


class Stage3ExecutorAgent(BaseAgent):
    name = "Stage3_ExecutorAgent"
    stage_number = 3

    def __init__(self, workspace, llm_factory=None, timeout_seconds: int = 900000):
        super().__init__(workspace, llm_factory)
        self.timeout_seconds = timeout_seconds

    def run(self, message: AgentMessage) -> AgentMessage:
        manifest_path = self.workspace.stage2_dir / "scripts_manifest.json"
        if not manifest_path.exists():
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=3,
                status="error",
                summary="Stage 2 scripts_manifest.json not found. Run Stage 2 first.",
            )

        scripts_manifest: List[Dict[str, Any]] = self.workspace.read_json(manifest_path)
        execution_results: List[Dict[str, Any]] = []
        failed_techniques: Dict[str, str] = {}
        artifacts: List[str] = []

        env = os.environ.copy()
        env["RISK_DATA_DIR"] = str(self.workspace.data_dir)
        env["RISK_OUTPUT_DIR"] = str(self.workspace.stage3_dir)

        for item in scripts_manifest:
            tech_id = item["technique_id"]
            script_path = Path(item["script_path"])
            log_path = self.workspace.stage3_dir / f"{tech_id}_execution.log"

            if not script_path.exists():
                result_record = {
                    "technique_id": tech_id,
                    "script_path": str(script_path),
                    "success": False,
                    "return_code": -1,
                    "duration_sec": 0.0,
                    "error": f"Script not found: {script_path}",
                    "outputs": {},
                }
                execution_results.append(result_record)
                failed_techniques[tech_id] = result_record["error"]
                continue

            print(f"  [Stage 3] Executing {script_path.name} ...")
            start_time = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=str(self.workspace.root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                duration = round(time.perf_counter() - start_time, 2)
                success = proc.returncode == 0
                stdout_text = proc.stdout or ""
                stderr_text = proc.stderr or ""
                return_code = proc.returncode
            except subprocess.TimeoutExpired as exc:
                duration = round(time.perf_counter() - start_time, 2)
                success = False
                stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr_text = f"Execution timed out after {self.timeout_seconds}s."
                return_code = -2

            log_content = (
                f"=== SCRIPT: {script_path.name} ===\n"
                f"RETURN CODE: {return_code}\n"
                f"DURATION: {duration}s\n\n"
                f"--- STDOUT ---\n{stdout_text}\n\n"
                f"--- STDERR ---\n{stderr_text}\n"
            )
            self.workspace.write_text(log_path, log_content)
            artifacts.append(str(log_path))

            output_inspection = self._inspect_expected_outputs(
                item.get("expected_output_files", {})
            )
            missing_outputs = [
                k for k, v in output_inspection.items() if not v.get("exists")
            ]

            if not success or missing_outputs:
                err_msg = stderr_text.strip() or (
                    f"Script exited with code {return_code}; missing outputs: {missing_outputs}"
                )
                failed_techniques[tech_id] = err_msg
                success = False

            for out_info in output_inspection.values():
                if out_info.get("exists"):
                    artifacts.append(out_info["path"])

            execution_results.append(
                {
                    "technique_id": tech_id,
                    "technique_name": item.get("technique_name", tech_id),
                    "script_path": str(script_path),
                    "log_path": str(log_path),
                    "success": success,
                    "return_code": return_code,
                    "duration_sec": duration,
                    "stdout_tail": stdout_text[-1500:],
                    "stderr_tail": stderr_text[-1500:],
                    "outputs": output_inspection,
                }
            )

        exec_manifest_path = self.workspace.write_json(
            self.workspace.stage3_dir / "execution_manifest.json", execution_results
        )
        artifacts.append(str(exec_manifest_path))

        succeeded = sum(1 for r in execution_results if r["success"])
        total = len(execution_results)
        status = (
            "success"
            if succeeded == total
            else ("partial_failure" if succeeded > 0 else "error")
        )

        return AgentMessage(
            sender=self.name,
            recipient="OrchestratorAgent",
            stage=3,
            status=status,
            summary=f"Executed {total} script(s): {succeeded} succeeded, {total - succeeded} failed.",
            payload={
                "execution_results": execution_results,
                "failed_techniques": failed_techniques,
            },
            artifacts=artifacts,
        )

    def _inspect_expected_outputs(
        self, expected_files: Dict[str, str]
    ) -> Dict[str, Dict[str, Any]]:
        inspected: Dict[str, Dict[str, Any]] = {}
        for role, filename in expected_files.items():
            file_path = self.workspace.stage3_dir / filename
            info: Dict[str, Any] = {
                "filename": filename,
                "path": str(file_path),
                "exists": file_path.exists(),
            }
            if file_path.exists():
                info["size_mb"] = round(file_path.stat().st_size / (1024 * 1024), 3)
                try:
                    df_head = pd.read_csv(file_path, nrows=10)
                    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                        row_count = max(sum(1 for _ in fh) - 1, 0)
                    info["row_count"] = row_count
                    info["columns"] = list(df_head.columns)
                    info["preview_rows"] = df_head.head(5).to_dict(orient="records")
                except Exception as exc:
                    info["parse_error"] = str(exc)
            inspected[role] = info
        return inspected
