import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


CACHE_VERSION = 1
PROFILE_CHUNK_SIZE = 200_000
INT_PATTERN = re.compile(r"^[+-]?\d+$")
FLOAT_PATTERN = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?$")
DATE_HINT_PATTERN = re.compile(
    r"(?:^|[_\s-])(?:date|dt|time|timestamp|datetime|start|end|from|to|created|updated|detected|detection)(?:$|[_\s-])",
    re.IGNORECASE,
)
DATE_SEP_PATTERN = re.compile(r"[-/:T\s]")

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
MAX_TOTAL_METADATA_CHARS = 150_000
SAMPLE_ROWS = 5
MAX_EXCEL_SHEETS = 5


class WorkspaceManager:
    """Manages workspace directories, dataset inspection, and stage artifacts."""

    def __init__(
        self,
        workspace_root: str,
        description_path: str,
        data_dir: Optional[str] = None,
    ):
        self.root = Path(workspace_root).expanduser().resolve()
        self.description_path = Path(description_path).expanduser().resolve()
        self.data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir
            else self.root / "00_input" / "data"
        )

        self.stage1_dir = self.root / "01_stage1_analysis"
        self.stage2_dir = self.root / "02_stage2_scripts"
        self.stage3_dir = self.root / "03_stage3_results"
        self.stage4_dir = self.root / "04_stage4_report"
        self.state_file = self.root / "pipeline_state.json"

        self._initialize_directories()

    def _initialize_directories(self) -> None:
        for directory in [
            self.root,
            self.root / "00_input",
            self.data_dir,
            self.stage1_dir,
            self.stage2_dir,
            self.stage3_dir,
            self.stage4_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def read_dataset_description(self) -> str:
        """Read dataset description/metadata from a single file OR recursively from a directory."""
        if not self.description_path.exists():
            raise FileNotFoundError(
                f"Dataset description path not found: {self.description_path}"
            )

        if self.description_path.is_file():
            return (
                f"=== FILE: {self.description_path.name} ===\n"
                f"{self._extract_metadata_file(self.description_path)}"
            )

        files = sorted(
            p
            for p in self.description_path.rglob("*")
            if p.is_file()
            and not any(
                part.startswith(".") or part in IGNORED_DIR_NAMES
                for part in p.relative_to(self.description_path).parts
            )
        )

        if not files:
            return f"[Metadata directory '{self.description_path}' contains no files.]"

        manifest_lines = [
            f"Metadata directory scanned: {self.description_path} ({len(files)} files found)",
            "File manifest:",
        ]
        for f in files:
            rel = f.relative_to(self.description_path)
            size_kb = f.stat().st_size / 1024
            manifest_lines.append(f"- {rel} ({size_kb:.1f} KB)")

        sections: List[str] = ["\n".join(manifest_lines)]
        total_chars = len(sections[0])

        for file_path in files:
            rel_path = file_path.relative_to(self.description_path)
            if total_chars >= MAX_TOTAL_METADATA_CHARS:
                sections.append(
                    f"=== FILE: {rel_path} ===\n"
                    "[Skipped detailed content: reached total metadata character budget; listed in manifest above.]"
                )
                continue

            content = self._extract_metadata_file(file_path)
            block = f"=== FILE: {rel_path} ===\n{content}"
            remaining = MAX_TOTAL_METADATA_CHARS - total_chars
            if len(block) > remaining:
                block = block[:remaining] + "\n...[truncated due to total metadata budget]"

            sections.append(block)
            total_chars += len(block)

        return "\n\n".join(sections)

    @classmethod
    def _extract_metadata_file(cls, file_path: Path) -> str:
        ext = file_path.suffix.lower()

        try:
            if ext in TEXT_EXTENSIONS:
                text = file_path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    return "[Empty text file]"
                if len(text) > MAX_TEXT_CHARS_PER_FILE:
                    return text[:MAX_TEXT_CHARS_PER_FILE] + "\n...[truncated]"
                return text

            if ext == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(file_path))
                pages = [page.extract_text() or "" for page in reader.pages]
                text = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
                if not text:
                    return f"[PDF has {len(reader.pages)} pages but no extractable text]"
                if len(text) > MAX_TEXT_CHARS_PER_FILE:
                    return text[:MAX_TEXT_CHARS_PER_FILE] + "\n...[truncated]"
                return text

            if ext == ".docx":
                import docx

                document = docx.Document(str(file_path))
                parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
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

            if ext in TABULAR_EXTENSIONS:
                sample = cls._read_tabular_sample(file_path)
                return (
                    f"Columns ({len(sample.columns)}): {list(sample.columns)}\n"
                    f"Dtypes:\n{sample.dtypes.to_string()}\n\n"
                    f"First {len(sample)} rows:\n{sample.to_string(index=False)}"
                )

            size_kb = file_path.stat().st_size / 1024
            return f"[Binary or unsupported file type '{ext or 'no extension'}', size: {size_kb:.1f} KB]"
        except Exception as exc:
            return f"[Could not read {file_path.name}: {exc}]"

    @staticmethod
    def _read_tabular_sample(file_path: Path, nrows: int = SAMPLE_ROWS) -> pd.DataFrame:
        ext = file_path.suffix.lower()

        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(file_path, nrows=nrows)

        if ext == ".parquet":
            return pd.read_parquet(file_path).head(nrows)

        sep = "\t" if ext == ".tsv" else None
        encodings = ("utf-8-sig", "utf-8", "cp1253", "latin-1")
        last_exc: Optional[Exception] = None

        for enc in encodings:
            try:
                if sep is None:
                    return pd.read_csv(
                        file_path,
                        sep=None,
                        engine="python",
                        nrows=nrows,
                        encoding=enc,
                    )
                return pd.read_csv(
                    file_path,
                    sep=sep,
                    nrows=nrows,
                    encoding=enc,
                )
            except Exception as exc:
                last_exc = exc

        try:
            return pd.read_csv(
                file_path,
                sep="," if sep is None else sep,
                nrows=nrows,
                encoding="utf-8",
                encoding_errors="replace",
            )
        except Exception:
            if last_exc is not None:
                raise last_exc
            raise

    @staticmethod
    def _detect_text_dialect(file_path: Path) -> Tuple[str, str]:
        """Detect encoding and delimiter for delimited text files."""
        ext = file_path.suffix.lower()
        encodings = ("utf-8-sig", "utf-8", "cp1253", "latin-1")
        sample_text = ""
        detected_encoding = "utf-8"

        for enc in encodings:
            try:
                with file_path.open("r", encoding=enc) as fh:
                    sample_text = fh.read(65_536)
                detected_encoding = enc
                break
            except UnicodeDecodeError:
                continue

        if ext == ".tsv":
            return detected_encoding, "\t"

        lines = [ln for ln in sample_text.splitlines()[:20] if ln.strip()]
        if lines:
            header = lines[0]
            candidates = (";", ",", "\t", "|")
            best_delim = None
            best_score = 0
            for delim in candidates:
                h_count = header.count(delim)
                if h_count == 0:
                    continue
                matching_lines = sum(1 for ln in lines[1:] if ln.count(delim) == h_count)
                score = matching_lines * 1000 + h_count
                if score > best_score:
                    best_score = score
                    best_delim = delim
            if best_delim is not None:
                return detected_encoding, best_delim

        try:
            dialect = csv.Sniffer().sniff(sample_text, delimiters=";,\t|")
            return detected_encoding, dialect.delimiter
        except csv.Error:
            return detected_encoding, ","

    @classmethod
    def _profile_csv_full(cls, file_path: Path) -> Dict[str, Any]:
        """
        Privacy-safe, constant-memory full-file schema profiler.
        Retries with fallback encodings if a non-UTF-8 byte appears mid-file.
        """
        detected_encoding, delimiter = cls._detect_text_dialect(file_path)
        fallback_order = [detected_encoding] + [
            enc for enc in ("cp1253", "latin-1") if enc != detected_encoding
        ]

        last_exc: Optional[Exception] = None
        for encoding in fallback_order:
            try:
                return cls._scan_csv_chunks(
                    file_path, delimiter=delimiter, encoding=encoding
                )
            except UnicodeDecodeError as exc:
                last_exc = exc
                continue

        assert last_exc is not None
        raise last_exc

    @classmethod
    def _scan_csv_chunks(
        cls, file_path: Path, delimiter: str, encoding: str
    ) -> Dict[str, Any]:
        total_rows = 0
        col_stats: Dict[str, Dict[str, Any]] = {}

        # Read header upfront so 0-row CSVs still retain column names
        header_df = pd.read_csv(
            file_path,
            sep=delimiter,
            encoding=encoding,
            nrows=0,
            dtype=str,
        )
        columns = list(header_df.columns)
        for col in columns:
            col_stats[col] = {
                "null_count": 0,
                "non_null_count": 0,
                "int_count": 0,
                "float_count": 0,
                "comma_decimal_count": 0,
                "non_numeric_count": 0,
                "parsed_date_count": 0,
                "unparseable_date_count": 0,
                "min_year": None,
                "max_year": None,
                "check_dates": bool(DATE_HINT_PATTERN.search(col)),
            }

        reader = pd.read_csv(
            file_path,
            sep=delimiter,
            encoding=encoding,
            dtype=str,
            keep_default_na=True,
            chunksize=PROFILE_CHUNK_SIZE,
            low_memory=False,
        )

        for chunk in reader:
            total_rows += len(chunk)

            for col in columns:
                st = col_stats[col]
                stripped = chunk[col].str.strip()
                is_missing = stripped.isna() | (stripped == "")
                null_n = int(is_missing.sum())
                non_null = stripped[~is_missing]
                non_null_n = len(non_null)

                st["null_count"] += null_n
                st["non_null_count"] += non_null_n

                if non_null_n == 0:
                    continue

                is_int = non_null.str.match(INT_PATTERN, na=False)
                is_float = non_null.str.match(FLOAT_PATTERN, na=False)

                int_n = int(is_int.sum())
                float_n = int(is_float.sum())
                non_num_n = non_null_n - float_n

                st["int_count"] += int_n
                st["float_count"] += float_n
                st["non_numeric_count"] += non_num_n

                if float_n > int_n:
                    st["comma_decimal_count"] += int(
                        non_null[is_float & ~is_int]
                        .str.contains(",", regex=False)
                        .sum()
                    )

                # Deduplicate before date parsing (much faster on multi-million-row CSVs)
                # and skip pure-numeric values that lack date/time separators
                if st["check_dates"] and non_num_n > 0:
                    vc = non_null.value_counts()
                    unique_vals = pd.Series(vc.index, dtype="string")
                    if unique_vals.str.contains(DATE_SEP_PATTERN, na=False).any():
                        parsed: Optional[pd.Series] = None
                        try:
                            parsed = pd.to_datetime(
                                unique_vals, errors="coerce", format="mixed"
                            )
                        except ValueError:
                            parsed = pd.to_datetime(
                                unique_vals, errors="coerce", format="mixed", utc=True
                            )
                        except Exception:
                            parsed = None

                        if parsed is not None and pd.api.types.is_datetime64_any_dtype(
                            parsed
                        ):
                            valid_mask = parsed.notna().to_numpy()
                            counts = vc.to_numpy()
                            st["parsed_date_count"] += int(counts[valid_mask].sum())
                            st["unparseable_date_count"] += int(
                                counts[~valid_mask].sum()
                            )
                            if valid_mask.any():
                                years = parsed[valid_mask].dt.year
                                c_min = int(years.min())
                                c_max = int(years.max())
                                st["min_year"] = (
                                    c_min
                                    if st["min_year"] is None
                                    else min(st["min_year"], c_min)
                                )
                                st["max_year"] = (
                                    c_max
                                    if st["max_year"] is None
                                    else max(st["max_year"], c_max)
                                )

        column_profiles: Dict[str, Dict[str, Any]] = {}
        dtypes_summary: Dict[str, str] = {}
        warnings: List[str] = []

        for col in columns:
            st = col_stats[col]
            nn = st["non_null_count"]
            has_nulls = st["null_count"] > 0

            if nn == 0:
                inferred = "empty"
                rec_dtype = "str"
            elif (
                st["check_dates"]
                and st["parsed_date_count"] > 0
                and (st["parsed_date_count"] / nn) >= 0.5
            ):
                inferred = "datetime_string"
                rec_dtype = "str (parse with pd.to_datetime(..., errors='coerce'))"
            elif st["non_numeric_count"] == 0 and st["int_count"] == nn:
                inferred = "nullable_integer" if has_nulls else "integer"
                rec_dtype = (
                    "str -> pd.to_numeric(..., errors='coerce')"
                    if has_nulls
                    else "int64 (or str)"
                )
            elif st["non_numeric_count"] == 0 and st["float_count"] == nn:
                if st["comma_decimal_count"] > 0:
                    inferred = "float_comma_decimal"
                    rec_dtype = (
                        "str -> replace(',', '.') -> pd.to_numeric(..., errors='coerce')"
                    )
                else:
                    inferred = "float"
                    rec_dtype = "float64"
            else:
                is_mixed = st["float_count"] > 0 and st["non_numeric_count"] > 0
                inferred = "mixed_alphanumeric" if is_mixed else "string"
                rec_dtype = "str"

            dtypes_summary[col] = inferred
            prof: Dict[str, Any] = {
                "inferred_type": inferred,
                "recommended_read_dtype": rec_dtype,
                "has_nulls": has_nulls,
                "null_pct": round((st["null_count"] / total_rows) * 100, 2)
                if total_rows
                else 0.0,
            }

            if inferred == "mixed_alphanumeric":
                prof["non_numeric_count"] = st["non_numeric_count"]
                warnings.append(
                    f"Column '{col}' mixes numeric and text values ({st['non_numeric_count']} non-numeric rows) — MUST load as str."
                )
            elif inferred == "nullable_integer":
                warnings.append(
                    f"Column '{col}' has {st['null_count']} missing values — NEVER pass non-nullable int32/int64 to read_csv."
                )
            elif inferred == "datetime_string":
                if st["unparseable_date_count"] > 0:
                    prof["unparseable_date_count"] = st["unparseable_date_count"]
                    warnings.append(
                        f"Column '{col}' has {st['unparseable_date_count']} unparseable date values — MUST use pd.to_datetime(..., errors='coerce')."
                    )
                if st["min_year"] is not None:
                    prof["date_year_range"] = [st["min_year"], st["max_year"]]
                    if st["min_year"] < 1900 or st["max_year"] > 2100:
                        prof["has_out_of_bounds_dates"] = True
                        warnings.append(
                            f"Column '{col}' has out-of-range years ({st['min_year']}..{st['max_year']}) — do NOT assign into datetime64[ns]; clip or coerce unrealistic years to NaT."
                        )

            column_profiles[col] = prof

        return {
            "encoding": encoding,
            "delimiter": delimiter,
            "row_count": total_rows,
            "columns": columns,
            "dtypes": dtypes_summary,
            "column_profiles": column_profiles,
            "data_quality_warnings": warnings,
        }

    def inspect_data_directory_metadata(
        self, use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Inspect filenames, dialects, row counts, and privacy-safe full-file column profiles
        in data_dir without exporting raw sensitive records to external LLMs.
        """
        inventory: List[Dict[str, Any]] = []
        if not self.data_dir.exists():
            return inventory

        cache_path = self.root / "00_input" / "data_schema_cache.json"
        cache: Dict[str, Any] = {}
        if use_cache and cache_path.exists():
            try:
                cache = self.read_json(cache_path)
            except Exception:
                cache = {}

        files = sorted(
            p
            for p in self.data_dir.rglob("*")
            if p.is_file()
            and not any(
                part.startswith(".") or part in IGNORED_DIR_NAMES
                for part in p.relative_to(self.data_dir).parts
            )
        )

        updated_cache: Dict[str, Any] = {}
        for file_path in files:
            rel_path = str(file_path.relative_to(self.data_dir))
            stat = file_path.stat()
            fingerprint = f"v{CACHE_VERSION}:{stat.st_size}:{stat.st_mtime_ns}"

            cached = cache.get(rel_path)
            if use_cache and cached and cached.get("_fingerprint") == fingerprint:
                entry = {k: v for k, v in cached.items() if k != "_fingerprint"}
                inventory.append(entry)
                updated_cache[rel_path] = cached
                continue

            entry: Dict[str, Any] = {
                "filename": file_path.name,
                "relative_path": rel_path,
                "path": str(file_path),
                "size_mb": round(stat.st_size / (1024 * 1024), 3),
            }
            suffix = file_path.suffix.lower()
            try:
                if suffix in (".csv", ".tsv"):
                    entry.update(self._profile_csv_full(file_path))
                elif suffix in TABULAR_EXTENSIONS:
                    sample = self._read_tabular_sample(file_path, nrows=SAMPLE_ROWS)
                    entry["columns"] = list(sample.columns)
                    entry["dtypes"] = {col: str(dt) for col, dt in sample.dtypes.items()}
                    if suffix in (".xlsx", ".xls"):
                        excel = pd.ExcelFile(file_path)
                        entry["sheets"] = excel.sheet_names[:MAX_EXCEL_SHEETS]
            except Exception as exc:
                entry["inspection_warning"] = str(exc)

            inventory.append(entry)
            if "inspection_warning" not in entry:
                updated_cache[rel_path] = {**entry, "_fingerprint": fingerprint}

        if use_cache:
            self.write_json(cache_path, updated_cache)

        return inventory

    def write_json(self, path: Path, data: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path

    def read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def write_text(self, path: Path, content: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    def save_state(self, state: Dict[str, Any]) -> None:
        state["updated_at"] = (
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        )
        self.write_json(self.state_file, state)