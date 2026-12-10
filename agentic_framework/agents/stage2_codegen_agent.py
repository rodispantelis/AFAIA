import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from base_agent import AgentMessage, BaseAgent
from llm_provider import extract_python_code

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "stage2_system_prompt.txt"
STAGE2_SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

MAX_GENERATION_ATTEMPTS = 3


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


def _normalize_technique(tech: Any, idx: int) -> Dict[str, Any]:
    if isinstance(tech, dict):
        return tech
    return {"id": f"method_{idx}", "name": str(tech), "description": str(tech)}


class Stage2CodeGenAgent(BaseAgent):
    name = "Stage2_CodeGenAgent"
    stage_number = 2

    def _generate_valid_script(
        self,
        base_user_prompt: str,
        tech_id: str,
        debug_prefix: Path,
    ) -> tuple[Optional[str], Optional[str]]:
        """Generate and validate a Python script with retries. Returns (code, error_summary)."""
        last_raw: Optional[str] = None
        last_error: str = "Unknown error"
        repair_note: str = ""

        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
            prompt = base_user_prompt
            if repair_note:
                prompt = f"{base_user_prompt}\n\n### PREVIOUS GENERATION ISSUE (ATTEMPT {attempt - 1})\n{repair_note}"

            session = self.llm_factory.create_session()
            try:
                raw_response = session.generate(
                    system_prompt=STAGE2_SYSTEM_PROMPT,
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
                    f"LLM returned empty response (0 chars) on attempt {attempt}/{MAX_GENERATION_ATTEMPTS}. "
                    f"Prompt length was {len(prompt)} chars."
                )
                repair_note = (
                    "Your previous response was completely empty. "
                    "Output ONLY the complete runnable Python script inside a single ```python ... ``` block."
                )
                continue

            python_code = _extract_code_with_fallback(raw_response)
            if not python_code:
                last_error = (
                    f"Could not extract Python code from {len(raw_response)}-char response "
                    f"on attempt {attempt}/{MAX_GENERATION_ATTEMPTS}."
                )
                repair_note = (
                    "No valid Python code block was detected in your previous output. "
                    "Return ONLY valid Python code inside ```python ... ```."
                )
                continue

            try:
                ast.parse(python_code)
                return python_code, None
            except SyntaxError as exc:
                last_error = (
                    f"Invalid Python syntax on attempt {attempt}/{MAX_GENERATION_ATTEMPTS}: "
                    f"{exc.msg} (line {exc.lineno})"
                )
                repair_note = (
                    f"Your previous Python script had a SyntaxError at line {exc.lineno}: {exc.msg}. "
                    "Fix the syntax error and return the complete runnable script."
                )

        raw_debug_path = debug_prefix.with_name(f"{debug_prefix.name}_raw_response.txt")
        prompt_debug_path = debug_prefix.with_name(f"{debug_prefix.name}_debug_prompt.txt")
        self.workspace.write_text(raw_debug_path, repr(last_raw))
        self.workspace.write_text(prompt_debug_path, base_user_prompt)

        return None, (
            f"Failed to generate valid Python code for {tech_id} after {MAX_GENERATION_ATTEMPTS} attempts. "
            f"Last error: {last_error} "
            f"Raw response saved to {raw_debug_path}; prompt saved to {prompt_debug_path}."
        )

    def run(self, message: AgentMessage) -> AgentMessage:
        stage1_report_path = self.workspace.stage1_dir / "stage1_report.json"
        stage1_report = self.workspace.read_json(stage1_report_path)
        description_text = self.workspace.read_dataset_description()
        data_inventory = self.workspace.inspect_data_directory_metadata()

        suggestions: List[Any] = stage1_report.get("clustering_suggestions", [])
        if not suggestions:
            return AgentMessage(
                sender=self.name,
                recipient="OrchestratorAgent",
                stage=2,
                status="error",
                summary="No clustering_suggestions found in Stage 1 report.",
            )

        target_ids = message.payload.get("target_technique_ids")
        error_context_map = message.payload.get("error_context_map", {})

        manifest_path = self.workspace.stage2_dir / "scripts_manifest.json"
        existing_manifest: Dict[str, Dict[str, Any]] = {}
        if manifest_path.exists():
            for item in self.workspace.read_json(manifest_path):
                existing_manifest[item["technique_id"]] = item

        manifest_entries: List[Dict[str, Any]] = []
        artifacts: List[str] = []

        for idx, raw_tech in enumerate(suggestions, start=1):
            tech = _normalize_technique(raw_tech, idx)
            tech_id = str(tech.get("id") or tech.get("technique_id") or f"method_{idx}")
            display_name = str(
                tech.get("name")
                or tech.get("technique_name")
                or tech.get("method")
                or tech.get("algorithm")
                or tech.get("title")
                or tech_id
            )
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", display_name).strip("_").lower() or f"method_{idx}"
            script_filename = f"cluster_{idx:02d}_{slug}.py"
            script_path = self.workspace.stage2_dir / script_filename

            if target_ids and tech_id not in target_ids and tech_id in existing_manifest:
                manifest_entries.append(existing_manifest[tech_id])
                artifacts.append(existing_manifest[tech_id]["script_path"])
                continue

            outputs = tech.get("expected_output_files") or {
                "entity_clusters": f"{tech_id}_entity_clusters.csv",
                "cluster_stats": f"{tech_id}_cluster_stats.csv",
            }

            user_prompt_parts = [
                f"### TARGET CLUSTERING TECHNIQUE ({tech_id})\n"
                + json.dumps(tech, indent=2),
                "### EXPECTED OUTPUT FILENAMES IN RISK_OUTPUT_DIR\n"
                + json.dumps(outputs, indent=2),
                "### FALLBACK PATHS\n"
                f"- RISK_DATA_DIR default: {self.workspace.data_dir}\n"
                f"- RISK_OUTPUT_DIR default: {self.workspace.stage3_dir}",
                "### DATASET DESCRIPTION & METADATA\n" + description_text,
                "### STAGE 1 ENTITIES & RELATIONSHIPS\n"
                + json.dumps(
                    {
                        "entities": stage1_report.get("entities", []),
                        "relationships": stage1_report.get("relationships", []),
                        "Results": stage1_report.get("Results", {}),
                    },
                    indent=2,
                ),
                "### AVAILABLE DATA FILES (SCHEMA ONLY)\n"
                + json.dumps(data_inventory, indent=2),
            ]

            if script_path.exists() and (message.human_feedback or tech_id in error_context_map):
                previous_code = self.workspace.read_text(script_path).strip()
                if previous_code:
                    user_prompt_parts.append(
                        "### PREVIOUS SCRIPT VERSION\n```python\n"
                        + previous_code
                        + "\n```"
                    )

            if tech_id in error_context_map:
                user_prompt_parts.append(
                    "### EXECUTION ERROR / DIAGNOSTICS FROM STAGE 3\n"
                    + error_context_map[tech_id]
                )

            if message.human_feedback:
                user_prompt_parts.append(
                    "### HUMAN SUPERVISOR GUIDANCE\n" + message.human_feedback
                )

            python_code, error_summary = self._generate_valid_script(
                base_user_prompt="\n\n".join(user_prompt_parts),
                tech_id=tech_id,
                debug_prefix=self.workspace.stage2_dir / f"cluster_{idx:02d}_{slug}",
            )

            if error_summary or not python_code:
                return AgentMessage(
                    sender=self.name,
                    recipient="OrchestratorAgent",
                    stage=2,
                    status="error",
                    summary=error_summary or f"Empty code generated for {tech_id}.",
                )

            self.workspace.write_text(script_path, python_code)

            entry = {
                "technique_id": tech_id,
                "technique_name": display_name,
                "algorithm": tech.get("algorithm", ""),
                "script_filename": script_filename,
                "script_path": str(script_path),
                "expected_output_files": outputs,
            }
            manifest_entries.append(entry)
            artifacts.append(str(script_path))

        self.workspace.write_json(manifest_path, manifest_entries)
        artifacts.append(str(manifest_path))

        return AgentMessage(
            sender=self.name,
            recipient="OrchestratorAgent",
            stage=2,
            status="success",
            summary=f"Generated {len(manifest_entries)} clustering script(s) in {self.workspace.stage2_dir}.",
            payload={"scripts_manifest": manifest_entries},
            artifacts=artifacts,
        )