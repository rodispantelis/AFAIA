import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from base_agent import AgentMessage, BaseAgent
from llm_provider import extract_python_code

PROMPT_PATH1 = Path(__file__).resolve().parent.parent / "prompts" / "stage4_codegen_system_prompt.txt"
STAGE4_CODEGEN_SYSTEM_PROMPT = PROMPT_PATH1.read_text(encoding="utf-8")

PROMPT_PATH2 = Path(__file__).resolve().parent.parent / "prompts" / "stage4_report_system_prompt.txt"
STAGE4_REPORT_SYSTEM_PROMPT = PROMPT_PATH2.read_text(encoding="utf-8")

MAX_CODEGEN_ATTEMPTS = 3
MAX_EXEC_REPAIR_ATTEMPTS = 2
MAX_STATS_CHARS_PER_METHOD = 25_000

DETAILED_ROLE_KEYWORDS = ("entity", "assignment", "member", "record", "detail", "point")
SUMMARY_ROLE_KEYWORDS = ("stat", "summary", "profile", "centroid", "cluster_info", "metric")


def _extract_code_with_fallback(raw_response: Optional[str]) -> str:
    if not raw_response:
        return ""

    extracted = extract_python_code(raw_response)
    if extracted and extracted.strip():
        return extracted.strip()

    fenced_blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        raw_response,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced_blocks:
        return max(fenced_blocks, key=len).strip()

    return raw_response.strip()


def _is_summary_output(role: str, filename: str) -> bool:
    role_l = role.lower()
    name_l = filename.lower()
    if any(k in role_l or k in name_l for k in DETAILED_ROLE_KEYWORDS):
        return False
    return any(k in role_l or k in name_l for k in SUMMARY_ROLE_KEYWORDS)


class Stage4AnalystAgent(BaseAgent):
    name = "Stage4_AnalystAgent"
    stage_number = 4

    def _sanitize_manifest_for_llm(
        self, execution_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Strip preview_rows from detailed entity-level outputs so raw entity IDs/records
        are never leaked to external LLMs, while preserving full schemas, row counts,
        and summary-table previews.
        """
        sanitized_list: List[Dict[str, Any]] = []
        for res in execution_results:
            entry = {
                k: v
                for k, v in res.items()
                if k not in {"stdout_tail", "stderr_tail"}
            }
            outputs = res.get("outputs", {})
            clean_outputs: Dict[str, Any] = {}
            for role, info in outputs.items():
                if not isinstance(info, dict):
                    clean_outputs[role] = info
                    continue
                clean_info = dict(info)
                filename = str(clean_info.get("filename", ""))
                if _is_summary_output(role, filename):
                    clean_info["file_category"] = "cluster_summary_table"
                else:
                    clean_info["file_category"] = "detailed_entity_assignments_full_dataset"
                    clean_info.pop("preview_rows", None)
                clean_outputs[role] = clean_info

            entry["outputs"] = clean_outputs
            sanitized_list.append(entry)
        return sanitized_list

    def _collect_cluster_stats_summaries(
        self, execution_results: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, str]]:
        """
        Read ONLY compact cluster-level summary CSVs (never detailed entity-level files)
        for successful Stage 3 techniques.
        """
        summaries: Dict[str, Dict[str, str]] = {}
        for res in execution_results:
            if not res.get("success", False):
                continue
            tech_id = res.get("technique_id", "unknown")
            outputs = res.get("outputs", {})
            method_summaries: Dict[str, str] = {}

            for role, info in outputs.items():
                if not isinstance(info, dict) or not info.get("exists"):
                    continue
                filename = str(info.get("filename", ""))
                if not _is_summary_output(role, filename):
                    continue

                stats_path = Path(info["path"])
                if not stats_path.exists():
                    stats_path = self.workspace.stage3_dir / filename
                if stats_path.exists():
                    content = self.workspace.read_text(stats_path)
                    if len(content) > MAX_STATS_CHARS_PER_METHOD:
                        content = (
                            content[:MAX_STATS_CHARS_PER_METHOD]
                            + "\n...[truncated due to summary character budget]"
                        )
                    method_summaries[role] = content

            if method_summaries:
                summaries[tech_id] = method_summaries

        return summaries

    def _generate_valid_script(
        self,
        base_user_prompt: str,
        debug_prefix: Path,
    ) -> tuple[Optional[str], Optional[str]]:
        """Generate and syntax-validate the Stage 4 fusion script with automatic retries."""
        last_raw: Optional[str] = None
        last_error = "Unknown generation error"
        repair_note = ""

        for attempt in range(1, MAX_CODEGEN_ATTEMPTS + 1):
            prompt = base_user_prompt
            if repair_note:
                prompt = (
                    f"{base_user_prompt}\n\n"
                    f"### PREVIOUS GENERATION ISSUE (ATTEMPT {attempt - 1})\n{repair_note}"
                )

            session = self.llm_factory.create_session()
            try:
                raw_response = session.generate(
                    system_prompt=STAGE4_CODEGEN_SYSTEM_PROMPT,
                    user_prompt=prompt,
                )
            except Exception as exc:
                last_raw = None
                last_error = f"LLM call raised {type(exc).__name__}: {exc}"
                repair_note = ""
                continue

            last_raw = raw_response
            if not raw_response or not str(raw_response).strip():
                last_error = (
                    f"LLM returned empty response (0 chars) on attempt "
                    f"{attempt}/{MAX_CODEGEN_ATTEMPTS}."
                )
                repair_note = (
                    "Your previous response was empty. Return ONLY a complete, runnable "
                    "Python script wrapped in a single ```python ... ``` block."
                )
                continue

            script_code = _extract_code_with_fallback(raw_response)
            if not script_code:
                last_error = (
                    f"Could not extract Python code from {len(raw_response)}-char response."
                )
                repair_note = (
                    "No valid Python code block was found. Return ONLY valid Python code "
                    "inside ```python ... ```."
                )
                continue

            try:
                ast.parse(script_code)
                return script_code, None
            except SyntaxError as exc:
                last_error = (
                    f"SyntaxError on attempt {attempt}/{MAX_CODEGEN_ATTEMPTS}: "
                    f"{exc.msg} (line {exc.lineno})"
                )
                repair_note = (
                    f"Your previous Python script had a SyntaxError at line {exc.lineno}: "
                    f"{exc.msg}. Fix the syntax error and return the complete runnable script."
                )

        raw_debug_path = debug_prefix.with_name(f"{debug_prefix.name}_raw_response.txt")
        self.workspace.write_text(raw_debug_path, repr(last_raw))
        return None, (
            f"Failed to generate valid Stage 4 fusion script after {MAX_CODEGEN_ATTEMPTS} "
            f"attempts. Last error: {last_error} Raw response saved to {raw_debug_path}."
        )

    def _run_fusion_script(self, script_path: Path) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["RISK_DATA_DIR"] = str(self.workspace.data_dir)
        env["RISK_STAGE3_DIR"] = str(self.workspace.stage3_dir)
        env["RISK_STAGE4_DIR"] = str(self.workspace.stage4_dir)

        print(f"  [Stage 4] Executing {script_path.name} ...")
        return subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(self.workspace.root),
            env=env,
            capture_output=True,
            text=True,
            timeout=900000,
        )

    def run(self, message: AgentMessage) -> AgentMessage:
        description_text = self.workspace.read_dataset_description()
        stage1_report = self.workspace.read_json(
            self.workspace.stage1_dir / "stage1_report.json"
        )
        exec_manifest_path = self.workspace.stage3_dir / "execution_manifest.json"
        if not exec_manifest_path.exists():
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=4,
                status="error",
                summary="Stage 3 execution_manifest.json not found. Run Stage 3 first.",
            )

        execution_results: List[Dict[str, Any]] = self.workspace.read_json(
            exec_manifest_path
        )
        successful_runs = [r for r in execution_results if r.get("success", False)]
        if not successful_runs:
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=4,
                status="error",
                summary=(
                    "No successful clustering runs found in Stage 3 execution_manifest.json. "
                    "Fix and re-run Stage 3 first."
                ),
            )

        sanitized_manifest = self._sanitize_manifest_for_llm(execution_results)
        cluster_stats_summaries = self._collect_cluster_stats_summaries(
            execution_results
        )

        fusion_script_path = self.workspace.stage4_dir / "run_overall_risk_fusion.py"
        log_path = self.workspace.stage4_dir / "overall_risk_fusion_execution.log"

        # --- Sub-step 4A: Generate Overall Risk Fusion Script (Isolated Session) ---
        base_prompt_parts = [
            "### WORKSPACE PATHS\n"
            f"- RISK_STAGE3_DIR default: {self.workspace.stage3_dir}\n"
            f"- RISK_STAGE4_DIR default: {self.workspace.stage4_dir}",
            "### STAGE 3 EXECUTION MANIFEST (FILE ROLES, SCHEMAS & ROW COUNTS — NO RAW ENTITY ROWS)\n"
            + json.dumps(sanitized_manifest, indent=2),
            "### CLUSTER-LEVEL SUMMARY STATISTICS (`cluster_stats` FOR SUCCESSFUL METHODS)\n"
            + json.dumps(cluster_stats_summaries, indent=2),
            "### STAGE 1 ENTITIES, RELATIONSHIPS & TARGET METADATA\n"
            + json.dumps(
                {
                    "entities": stage1_report.get("entities", []),
                    "relationships": stage1_report.get("relationships", []),
                    "Results": stage1_report.get("Results", {}),
                },
                indent=2,
            ),
            "### STAGE 1 CLUSTERING METHOD DESCRIPTIONS\n"
            + json.dumps(stage1_report.get("clustering_suggestions", []), indent=2),
        ]

        if fusion_script_path.exists() and message.human_feedback:
            prev_code = self.workspace.read_text(fusion_script_path).strip()
            if prev_code:
                base_prompt_parts.append(
                    "### PREVIOUS FUSION SCRIPT\n```python\n" + prev_code + "\n```"
                )

        if message.human_feedback:
            base_prompt_parts.append(
                "### HUMAN SUPERVISOR REFINEMENT FEEDBACK\n" + message.human_feedback
            )

        script_code, gen_error = self._generate_valid_script(
            base_user_prompt="\n\n".join(base_prompt_parts),
            debug_prefix=self.workspace.stage4_dir / "run_overall_risk_fusion",
        )
        if gen_error or not script_code:
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=4,
                status="error",
                summary=gen_error or "Stage 4 failed to generate a valid Python script.",
            )

        self.workspace.write_text(fusion_script_path, script_code)

        # --- Sub-step 4B: Execute Fusion Script Locally (with automatic self-repair on failure) ---
        proc: Optional[subprocess.CompletedProcess[str]] = None
        for exec_attempt in range(1, MAX_EXEC_REPAIR_ATTEMPTS + 2):
            proc = self._run_fusion_script(fusion_script_path)
            self.workspace.write_text(
                log_path,
                (
                    f"ATTEMPT: {exec_attempt}\n"
                    f"RETURN CODE: {proc.returncode}\n\n"
                    f"--- STDOUT ---\n{proc.stdout}\n\n"
                    f"--- STDERR ---\n{proc.stderr}"
                ),
            )
            if proc.returncode == 0:
                break

            if exec_attempt <= MAX_EXEC_REPAIR_ATTEMPTS:
                print(
                    f"  [Stage 4] Script failed (exit code {proc.returncode}); "
                    f"attempting automatic repair ({exec_attempt}/{MAX_EXEC_REPAIR_ATTEMPTS})..."
                )
                repair_prompt = "\n\n".join(
                    base_prompt_parts
                    + [
                        "### FAILED FUSION SCRIPT\n```python\n"
                        + script_code
                        + "\n```",
                        "### RUNTIME ERROR TRACEBACK\n"
                        + (proc.stderr or proc.stdout or "Non-zero exit code")[-4000:],
                        "### TASK\nFix the runtime error above and return the complete, "
                        "runnable Python script inside ```python ... ```.",
                    ]
                )
                repaired_code, repair_err = self._generate_valid_script(
                    base_user_prompt=repair_prompt,
                    debug_prefix=self.workspace.stage4_dir
                    / f"run_overall_risk_fusion_repair_{exec_attempt}",
                )
                if repair_err or not repaired_code:
                    break
                script_code = repaired_code
                self.workspace.write_text(fusion_script_path, script_code)

        assert proc is not None
        if proc.returncode != 0:
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=4,
                status="error",
                summary=(
                    f"Overall risk fusion script failed (exit code {proc.returncode}). "
                    f"Inspect {log_path} or choose [r] Refine to guide Stage 4."
                ),
                payload={"stderr": (proc.stderr or "")[-2000:]},
                artifacts=[str(fusion_script_path), str(log_path)],
            )

        # --- Sub-step 4C: Synthesize Final Analytical Report (Summary Tables Only) ---
        summary_csv_path = self.workspace.stage4_dir / "overall_risk_summary.csv"
        if not summary_csv_path.exists():
            legacy_summary = self.workspace.stage4_dir / "consensus_summary_table.csv"
            if legacy_summary.exists():
                summary_csv_path = legacy_summary

        metrics_json_path = self.workspace.stage4_dir / "overall_risk_metrics.json"
        if not metrics_json_path.exists():
            legacy_metrics = self.workspace.stage4_dir / "consensus_metrics.json"
            if legacy_metrics.exists():
                metrics_json_path = legacy_metrics

        ratings_csv_path = self.workspace.stage4_dir / "final_entity_risk_ratings.csv"

        summary_table_text = (
            self.workspace.read_text(summary_csv_path)[:MAX_STATS_CHARS_PER_METHOD]
            if summary_csv_path.exists()
            else "(overall_risk_summary.csv not produced)"
        )
        metrics_text = (
            self.workspace.read_text(metrics_json_path)[:MAX_STATS_CHARS_PER_METHOD]
            if metrics_json_path.exists()
            else "{}"
        )

        # Note: final_entity_risk_ratings.csv and Stage 3 entity_clusters are NEVER passed to the LLM
        report_prompt_parts = [
            "### DATASET DESCRIPTION\n" + description_text,
            "### CLUSTERING TECHNIQUES EVALUATED\n"
            + json.dumps(stage1_report.get("clustering_suggestions", []), indent=2),
            "### PER-ALGORITHM CLUSTER STATISTICS (SUMMARIES ONLY)\n"
            + json.dumps(cluster_stats_summaries, indent=2),
            "### OVERALL RISK FUSION SUMMARY TABLE\n" + summary_table_text,
            "### OVERALL RISK FUSION METRICS & METHODOLOGY\n" + metrics_text,
            "### FUSION EXECUTION STDOUT\n" + (proc.stdout or "")[-3000:],
        ]
        if message.human_feedback:
            report_prompt_parts.append(
                "### HUMAN SUPERVISOR REPORT FOCUS / FEEDBACK\n" + message.human_feedback
            )

        session_4b = self.llm_factory.create_session()
        final_report_md = session_4b.generate(
            system_prompt=STAGE4_REPORT_SYSTEM_PROMPT,
            user_prompt="\n\n".join(report_prompt_parts),
        )
        if not final_report_md or not final_report_md.strip():
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=4,
                status="error",
                summary="Stage 4B returned an empty final Markdown report.",
                artifacts=[str(fusion_script_path), str(log_path)],
            )

        report_path = self.workspace.write_text(
            self.workspace.stage4_dir / "final_risk_report.md", final_report_md
        )

        artifacts = [
            str(fusion_script_path),
            str(log_path),
            str(report_path),
        ]
        for optional_path in [ratings_csv_path, summary_csv_path, metrics_json_path]:
            if optional_path.exists():
                artifacts.append(str(optional_path))

        return AgentMessage(
            sender=self.name,
            recipient="OrchestratorAgent",
            stage=4,
            status="success",
            summary=(
                "Overall risk fusion complete (full dataset processed) and conclusive "
                f"risk report generated at {report_path}."
            ),
            payload={
                "overall_risk_summary": summary_table_text,
                "report_path": str(report_path),
            },
            artifacts=artifacts,
        )
