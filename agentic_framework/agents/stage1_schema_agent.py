import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from base_agent import AgentMessage, BaseAgent
from llm_provider import extract_json_block

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "stage1_system_prompt.txt"
STAGE1_SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

TEXT_EXTENSIONS: Set[str] = {
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".py",
    ".sql",
    ".rst",
    ".ini",
    ".cfg",
    ".log",
}
TABULAR_EXTENSIONS: Set[str] = {".csv", ".tsv", ".xlsx", ".xls", ".parquet"}
IGNORED_DIR_NAMES: Set[str] = {"__pycache__", ".git", ".venv", "venv", "node_modules"}

MAX_TEXT_CHARS_PER_FILE = 25_000
MAX_TOTAL_DIR_CHARS = 150_000
SAMPLE_ROWS = 5
MAX_EXCEL_SHEETS = 5


class Stage1SchemaAgent(BaseAgent):
    name = "Stage1_SchemaAgent"
    stage_number = 1

    def run(self, message: AgentMessage) -> AgentMessage:
        scanned_dirs: Set[Path] = set()
        description_text = self._load_dataset_description(scanned_dirs)
        data_inventory = self._load_data_inventory()
        extra_data_dir_context = self._load_additional_data_directory_files(scanned_dirs)

        user_prompt_parts = [
            "### DATASET DESCRIPTION & METADATA\n" + description_text,
            "### LOCAL DATA DIRECTORY SCHEMA INVENTORY (HEADERS ONLY)\n"
            + json.dumps(data_inventory, indent=2, default=str),
        ]

        if extra_data_dir_context:
            user_prompt_parts.append(
                "### FULL DIRECTORY FILE INSPECTION (ALL DISCOVERED FILES)\n"
                + extra_data_dir_context
            )

        user_prompt_parts.append(
            "### TASK\n"
            "1. Identify entities and possible relationships between the tables "
            "(foreign keys, shared fields, implicit semantic links).\n"
            "2. Suggest clustering techniques to group similar data samples across "
            "these tables for risk estimation.\n"
            "3. Return your output strictly as the JSON object specified in the system instructions."
        )

        if message.human_feedback:
            prev_report_path = self.workspace.stage1_dir / "stage1_report.json"
            prev_context = (
                self.workspace.read_text(prev_report_path)
                if prev_report_path.exists()
                else ""
            )
            user_prompt_parts.append(
                "### PREVIOUS DRAFT REPORT\n"
                + prev_context
                + "\n\n### HUMAN SUPERVISOR REFINEMENT FEEDBACK\n"
                + message.human_feedback
            )

        # Fresh, isolated LLM session for Stage 1
        session = self.llm_factory.create_session()
        raw_response = session.generate(
            system_prompt=STAGE1_SYSTEM_PROMPT,
            user_prompt="\n\n".join(user_prompt_parts),
        )

        # Save raw output immediately so paid API responses are never lost
        self.workspace.write_text(
            self.workspace.stage1_dir / "stage1_raw_response.txt", raw_response
        )

        report_json: Dict[str, Any] = self._parse_or_repair_json(session, raw_response)

        json_path = self.workspace.write_json(
            self.workspace.stage1_dir / "stage1_report.json", report_json
        )
        md_summary = self._render_markdown_summary(report_json)
        md_path = self.workspace.write_text(
            self.workspace.stage1_dir / "stage1_summary.md", md_summary
        )

        suggestions = report_json.get("clustering_suggestions", [])
        return AgentMessage(
            sender=self.name,
            recipient="OrchestratorAgent",
            stage=1,
            status="success",
            summary=(
                f"Identified {len(report_json.get('relationships', []))} relationships, and "
                f"{len(suggestions)} clustering techniques."
            ),
            payload={"stage1_report": report_json},
            artifacts=[str(json_path), str(md_path)],
        )

    @staticmethod
    def _parse_or_repair_json(session: Any, raw_response: str) -> Dict[str, Any]:
        """Parse JSON directly, repair locally if possible, or ask the LLM to fix syntax."""
        try:
            return extract_json_block(raw_response)
        except Exception as first_err:
            try:
                from json_repair import repair_json  # type: ignore

                repaired = repair_json(raw_response, return_objects=True)
                if isinstance(repaired, dict):
                    return repaired
            except ImportError:
                pass

            fix_prompt = (
                f"Your previous JSON response had a syntax error: {first_err}\n"
                "Return the exact same content as strictly valid JSON with all "
                "internal double quotes properly escaped (\\\") and no markdown fences."
            )
            fixed_response = session.generate(
                system_prompt="You are a JSON syntax repair utility. Output ONLY valid JSON.",
                user_prompt=fix_prompt,
            )
            return extract_json_block(fixed_response)

    # ------------------------------------------------------------------
    # Directory & Multi-File Inspection Helpers
    # ------------------------------------------------------------------

    def _load_dataset_description(self, scanned_dirs: Set[Path]) -> str:
        """Read dataset description from a single file OR recursively from a directory."""
        desc_path = self._resolve_workspace_path(
            candidate_names=[
                "dataset_description_path",
                "description_path",
                "metadata_path",
                "description_file",
                "metadata_file",
            ],
            keywords=("desc", "meta"),
        )

        if desc_path is not None and desc_path.is_dir():
            resolved = desc_path.resolve()
            scanned_dirs.add(resolved)
            return self._scan_directory_all_files(resolved)

        try:
            return self.workspace.read_dataset_description()
        except (PermissionError, IsADirectoryError) as exc:
            failed_path = Path(str(exc.filename)) if exc.filename else None
            if failed_path is not None and failed_path.is_dir():
                resolved = failed_path.resolve()
                scanned_dirs.add(resolved)
                return self._scan_directory_all_files(resolved)
            raise

    def _load_data_inventory(self) -> Any:
        """Safely invoke workspace metadata inspection."""
        try:
            return self.workspace.inspect_data_directory_metadata()
        except Exception as exc:
            return {"warning": f"inspect_data_directory_metadata failed: {exc}"}

    def _load_additional_data_directory_files(self, scanned_dirs: Set[Path]) -> str:
        """Scan all files in the raw data directory if it was not already scanned."""
        data_dir = self._resolve_workspace_path(
            candidate_names=[
                "data_dir",
                "raw_data_dir",
                "dataset_dir",
                "input_data_dir",
                "source_data_dir",
            ],
            keywords=("data_dir", "dataset_dir", "raw_data"),
        )
        if data_dir is None or not data_dir.is_dir():
            return ""

        resolved = data_dir.resolve()
        if resolved in scanned_dirs:
            return ""

        scanned_dirs.add(resolved)
        return self._scan_directory_all_files(resolved)

    def _resolve_workspace_path(
        self,
        candidate_names: List[str],
        keywords: tuple[str, ...],
    ) -> Optional[Path]:
        """Inspect workspace attributes to locate a configured file or directory path."""
        for attr in candidate_names:
            val = getattr(self.workspace, attr, None)
            path = self._coerce_existing_path(val)
            if path is not None:
                return path

        for attr, val in vars(self.workspace).items():
            lower_attr = attr.lower()
            if any(k in lower_attr for k in keywords):
                path = self._coerce_existing_path(val)
                if path is not None:
                    return path

        return None

    @staticmethod
    def _coerce_existing_path(value: Any) -> Optional[Path]:
        if isinstance(value, Path):
            return value if value.exists() else None
        if isinstance(value, str) and value.strip():
            cleaned = value.strip().strip('"').strip("'")
            p = Path(cleaned)
            return p if p.exists() else None
        return None

    def _scan_directory_all_files(self, root_dir: Path) -> str:
        """Recursively discover and summarize all files inside root_dir."""
        files = sorted(
            p
            for p in root_dir.rglob("*")
            if p.is_file()
            and not any(
                part.startswith(".") or part in IGNORED_DIR_NAMES
                for part in p.relative_to(root_dir).parts
            )
        )

        if not files:
            return f"[Directory '{root_dir}' contains no files.]"

        manifest_lines = [f"Directory scanned: {root_dir} ({len(files)} files found)", "File manifest:"]
        for f in files:
            rel = f.relative_to(root_dir)
            size_kb = f.stat().st_size / 1024
            manifest_lines.append(f"- {rel} ({size_kb:.1f} KB)")

        sections: List[str] = ["\n".join(manifest_lines)]
        total_chars = len(sections[0])

        for file_path in files:
            rel_path = file_path.relative_to(root_dir)
            if total_chars >= MAX_TOTAL_DIR_CHARS:
                sections.append(
                    f"=== FILE: {rel_path} ===\n"
                    "[Skipped detailed content: reached total prompt character budget; file is listed in manifest above.]"
                )
                continue

            content = self._extract_file_content(file_path)
            block = f"=== FILE: {rel_path} ===\n{content}"
            remaining = MAX_TOTAL_DIR_CHARS - total_chars
            if len(block) > remaining:
                block = block[:remaining] + "\n...[truncated due to total directory budget]"

            sections.append(block)
            total_chars += len(block)

        return "\n\n".join(sections)

    @classmethod
    def _extract_file_content(cls, file_path: Path) -> str:
        ext = file_path.suffix.lower()

        try:
            if ext in TEXT_EXTENSIONS:
                return cls._read_text_file(file_path)

            if ext == ".pdf":
                return cls._read_pdf_file(file_path)

            if ext == ".docx":
                return cls._read_docx_file(file_path)

            if ext in TABULAR_EXTENSIONS:
                return cls._read_tabular_preview(file_path)

            size_kb = file_path.stat().st_size / 1024
            return f"[Binary or unsupported file type '{ext or 'no extension'}', size: {size_kb:.1f} KB]"
        except Exception as exc:
            return f"[Error reading file: {exc}]"

    @staticmethod
    def _read_text_file(file_path: Path) -> str:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return "[Empty text file]"
        if len(text) > MAX_TEXT_CHARS_PER_FILE:
            return text[:MAX_TEXT_CHARS_PER_FILE] + "\n...[truncated]"
        return text

    @staticmethod
    def _read_pdf_file(file_path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError:
            try:
                from PyPDF2 import PdfReader  # type: ignore
            except ImportError:
                return "[PDF detected, but neither 'pypdf' nor 'PyPDF2' is installed]"

        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
        if not text:
            return f"[PDF has {len(reader.pages)} pages but no extractable text (may be scanned images)]"
        if len(text) > MAX_TEXT_CHARS_PER_FILE:
            return text[:MAX_TEXT_CHARS_PER_FILE] + "\n...[truncated]"
        return text

    @staticmethod
    def _read_docx_file(file_path: Path) -> str:
        try:
            import docx
        except ImportError:
            return "[DOCX detected, but 'python-docx' is not installed]"

        document = docx.Document(str(file_path))
        parts: List[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    parts.append(row_text)
        text = "\n".join(parts).strip()
        if not text:
            return "[DOCX contains no extractable text]"
        if len(text) > MAX_TEXT_CHARS_PER_FILE:
            return text[:MAX_TEXT_CHARS_PER_FILE] + "\n...[truncated]"
        return text

    @classmethod
    def _read_tabular_preview(cls, file_path: Path) -> str:
        try:
            import pandas as pd
        except ImportError:
            return "[Tabular file detected, but 'pandas' is not installed]"

        ext = file_path.suffix.lower()
        size_mb = file_path.stat().st_size / (1024 * 1024)

        if ext in {".xlsx", ".xls"}:
            excel = pd.ExcelFile(file_path)
            sheet_names = excel.sheet_names
            blocks = [f"Excel workbook ({size_mb:.2f} MB) | Sheets ({len(sheet_names)}): {sheet_names}"]
            for sheet in sheet_names[:MAX_EXCEL_SHEETS]:
                df = excel.parse(sheet_name=sheet, nrows=SAMPLE_ROWS)
                blocks.append(
                    f"-- Sheet: {sheet} --\n"
                    f"Columns ({len(df.columns)}): {list(df.columns)}\n"
                    f"Dtypes:\n{df.dtypes.to_string()}\n"
                    f"First {len(df)} rows:\n{df.to_string(index=False)}"
                )
            if len(sheet_names) > MAX_EXCEL_SHEETS:
                blocks.append(f"...[{len(sheet_names) - MAX_EXCEL_SHEETS} additional sheets omitted]")
            return "\n\n".join(blocks)

        if ext == ".parquet":
            df = pd.read_parquet(file_path).head(SAMPLE_ROWS)
            return (
                f"Parquet file ({size_mb:.2f} MB)\n"
                f"Columns ({len(df.columns)}): {list(df.columns)}\n"
                f"Dtypes:\n{df.dtypes.to_string()}\n\n"
                f"First {len(df)} rows:\n{df.to_string(index=False)}"
            )

        if ext == ".tsv":
            df = cls._read_delimited_sample(pd, file_path, sep="\t")
        else:
            df = cls._read_delimited_sample(pd, file_path, sep=None)

        return (
            f"Delimited tabular file ({size_mb:.2f} MB)\n"
            f"Columns ({len(df.columns)}): {list(df.columns)}\n"
            f"Dtypes:\n{df.dtypes.to_string()}\n\n"
            f"First {len(df)} rows:\n{df.to_string(index=False)}"
        )

    @staticmethod
    def _read_delimited_sample(pd: Any, file_path: Path, sep: Optional[str]) -> Any:
        encodings = ("utf-8-sig", "utf-8", "cp1253", "latin-1")
        last_exc: Optional[Exception] = None

        for enc in encodings:
            try:
                if sep is None:
                    return pd.read_csv(
                        file_path,
                        sep=None,
                        engine="python",
                        nrows=SAMPLE_ROWS,
                        encoding=enc,
                    )
                return pd.read_csv(
                    file_path,
                    sep=sep,
                    nrows=SAMPLE_ROWS,
                    encoding=enc,
                )
            except Exception as exc:
                last_exc = exc

        # Final fallback with comma delimiter and replacement for invalid bytes
        try:
            return pd.read_csv(
                file_path,
                sep="," if sep is None else sep,
                nrows=SAMPLE_ROWS,
                encoding="utf-8",
                encoding_errors="replace",
            )
        except Exception:
            if last_exc is not None:
                raise last_exc
            raise

    # ------------------------------------------------------------------
    # Markdown Rendering
    # ------------------------------------------------------------------
    
    @staticmethod
    def _render_markdown_summary(report: Dict[str, Any]) -> str:
        lines = ["# Stage 1: Dataset Analysis & Clustering Plan\n"]

        results = report.get("Results", {})
        if isinstance(results, dict) and results:
            lines.append("## Results & Overview")
            if results.get("executive_summary"):
                lines.append(f"{results['executive_summary']}\n")
            for k, v in results.items():
                if k != "executive_summary" and v not in (None, "", [], {}):
                    lines.append(f"- **{k}**: {v}")
            lines.append("")
        elif isinstance(results, str) and results.strip():
            lines.append(f"## Results & Overview\n{results}\n")

        lines.append("## Identified Relationships")
        for rel in report.get("relationships", []):
            if isinstance(rel, dict):
                if "from_table" in rel or "to_table" in rel:
                    lines.append(
                        f"- **{rel.get('from_table', '?')} -> {rel.get('to_table', '?')}** "
                        f"(keys: `{rel.get('join_keys', [])}`): {rel.get('rationale', '')}"
                    )
                else:
                    summary_pairs = ", ".join(f"**{k}**: {v}" for k, v in rel.items())
                    lines.append(f"- {summary_pairs}")
            else:
                lines.append(f"- {rel}")

        lines.append("\n## Suggested Clustering Techniques")
        for idx, tech in enumerate(report.get("clustering_suggestions", []), 1):
            if isinstance(tech, dict):
                title = tech.get("name") or tech.get("technique") or tech.get("method") or f"Method {idx}"
                algo = tech.get("algorithm") or tech.get("model") or ""
                header = f"{idx}. **{title}**" + (f" (`{algo}`)" if algo else "")
                lines.append(header)
                for k, v in tech.items():
                    if k not in {"name", "technique", "method", "algorithm", "model"} and v not in (None, "", [], {}):
                        lines.append(f"   - **{k}**: {v}")
            else:
                lines.append(f"{idx}. {tech}")

        return "\n".join(lines)
        
        
        
