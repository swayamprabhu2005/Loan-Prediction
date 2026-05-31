"""
runnotebook.py
==============
Converts a Google Colab-exported Python script (.py) into a fully structured
Jupyter Notebook (.ipynb) that opens correctly in Google Colab.

Usage:
    python runnotebook.py

Output:
    Loan_Prediction.ipynb  (in the same directory as this script)
"""

import json
import re
import sys
import uuid
from pathlib import Path

# ------------------------------------------------------------------------------
# CONFIGURATION - edit these paths if needed
# ------------------------------------------------------------------------------
INPUT_PY_FILE  = Path(__file__).parent / "Data_Mining_Case_Study.py"
OUTPUT_NB_FILE = Path(__file__).parent / "Loan_Prediction.ipynb"


# ------------------------------------------------------------------------------
# HELPER: generate a unique cell ID (Jupyter 4.5+ requirement)
# ------------------------------------------------------------------------------
def make_cell_id() -> str:
    """Return a short random hex string suitable for a Jupyter cell ID."""
    return uuid.uuid4().hex[:16]


# ------------------------------------------------------------------------------
# HELPER: decide whether a block of lines is a Markdown cell
# ------------------------------------------------------------------------------
def is_markdown_block(lines: list[str]) -> tuple[bool, str]:
    """
    Detect two patterns that Colab uses to embed Markdown in .py exports:

    Pattern A - triple-quoted string used as a standalone statement:
        \"\"\"## Section heading\"\"\"
        or multi-line:
        \"\"\"
        ## Heading
        Some description.
        \"\"\"

    Pattern B - comment lines whose first non-empty line starts with #
    followed only by more comment lines (section-comment blocks).

    Returns (True, markdown_text) when a Markdown block is detected,
    otherwise (False, "").
    """
    stripped = [l.rstrip() for l in lines]
    joined   = "\n".join(stripped).strip()

    # Pattern A: triple-quoted docstring acting as Markdown
    if joined.startswith('"""') and joined.endswith('"""') and len(joined) >= 6:
        inner = joined[3:-3].strip()
        if inner:
            return True, inner

    # Pattern B: every non-empty line is a Python comment (#)
    non_empty = [l for l in stripped if l.strip()]
    if non_empty and all(l.lstrip().startswith("#") for l in non_empty):
        # Heuristic: treat as Markdown only when the first comment line
        # looks like a section header (## / ### / bold word / all-caps word)
        first = non_empty[0].lstrip("# ").strip()
        header_pattern = re.compile(
            r"^(#{1,6}\s|STEP\s+\d|[A-Z][A-Z\s]+:?$|={3,}|-{3,})"
        )
        if header_pattern.match(first):
            md_lines = [l.lstrip("# ").rstrip() for l in stripped]
            return True, "\n".join(md_lines).strip()

    return False, ""


# ------------------------------------------------------------------------------
# CORE: split raw Python source into logical cell-blocks
# ------------------------------------------------------------------------------
def split_into_blocks(source: str) -> list[list[str]]:
    """
    Split the source into a list of line-groups (blocks). Each block will
    become one notebook cell. Splitting rules:

    1. A triple-quoted string on its own always gets its own block.
    2. A blank-line run (2+ consecutive blank lines) signals a cell boundary.
    3. Import clusters are grouped together.
    4. Top-level function / class definitions start a new block.
    """
    lines = source.splitlines(keepends=False)
    blocks: list[list[str]] = []
    current: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]

        # Triple-quoted standalone string (Colab Markdown cell marker)
        if line.strip().startswith('"""') or line.strip().startswith("'''"):
            if current:
                blocks.append(current)
                current = []

            quote = '"""' if line.strip().startswith('"""') else "'''"
            triple_block = [line]

            rest = line.strip()[3:]
            if quote in rest:
                blocks.append(triple_block)
                i += 1
                continue

            i += 1
            while i < len(lines):
                triple_block.append(lines[i])
                if quote in lines[i]:
                    break
                i += 1

            blocks.append(triple_block)
            i += 1
            continue

        # Two or more consecutive blank lines -> cell boundary
        if line.strip() == "":
            current.append(line)
            blank_count = 0
            while i < len(lines) and lines[i].strip() == "":
                blank_count += 1
                i += 1
            if blank_count >= 2:
                if current:
                    blocks.append(current)
                    current = []
            continue

        # Top-level def / class starts a new block
        if re.match(r"^(def |class )", line) and current:
            blocks.append(current)
            current = []

        current.append(line)
        i += 1

    if current:
        blocks.append(current)

    # Remove blocks that are entirely blank
    blocks = [b for b in blocks if any(l.strip() for l in b)]
    return blocks


# ------------------------------------------------------------------------------
# CORE: convert a block to a nbformat cell dict
# ------------------------------------------------------------------------------
def block_to_cell(block: list[str]) -> dict:
    """
    Given a block of lines, return an nbformat 4 cell dictionary.
    Determines automatically whether the block should be a Markdown or Code cell.
    """
    is_md, md_text = is_markdown_block(block)

    if is_md:
        source_lines = md_text.splitlines(keepends=True)
        if source_lines and source_lines[-1].endswith("\n"):
            source_lines[-1] = source_lines[-1].rstrip("\n")
        return {
            "cell_type": "markdown",
            "id": make_cell_id(),
            "metadata": {},
            "source": source_lines,
        }
    else:
        raw = "\n".join(block)
        raw = raw.strip("\n")
        source_lines = (raw + "\n").splitlines(keepends=True)
        if source_lines and source_lines[-1] == "\n":
            source_lines.pop()
        elif source_lines:
            source_lines[-1] = source_lines[-1].rstrip("\n")
        return {
            "cell_type": "code",
            "id": make_cell_id(),
            "metadata": {},
            "source": source_lines,
            "outputs": [],
            "execution_count": None,
        }


# ------------------------------------------------------------------------------
# CORE: merge tiny orphan code blocks with the next real code block
# ------------------------------------------------------------------------------
def merge_orphan_imports(cells: list[dict]) -> list[dict]:
    """
    After cell conversion, consecutive code cells that each contain only
    import statements are merged into one cell.
    """
    merged: list[dict] = []
    i = 0
    while i < len(cells):
        cell = cells[i]
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            all_imports = all(
                l.strip() == "" or l.strip().startswith(("import ", "from "))
                for l in src.splitlines()
            )
            if all_imports:
                combined_src = src
                j = i + 1
                while j < len(cells) and cells[j]["cell_type"] == "code":
                    next_src = "".join(cells[j]["source"])
                    next_all_imports = all(
                        l.strip() == "" or l.strip().startswith(("import ", "from "))
                        for l in next_src.splitlines()
                    )
                    if next_all_imports:
                        combined_src += "\n" + next_src
                        j += 1
                    else:
                        break
                if j > i + 1:
                    new_lines = (combined_src.strip() + "\n").splitlines(keepends=True)
                    new_lines[-1] = new_lines[-1].rstrip("\n")
                    merged_cell = {
                        "cell_type": "code",
                        "id": make_cell_id(),
                        "metadata": {},
                        "source": new_lines,
                        "outputs": [],
                        "execution_count": None,
                    }
                    merged.append(merged_cell)
                    i = j
                    continue
        merged.append(cell)
        i += 1
    return merged

# ------------------------------------------------------------------------------
# CORE: build the full notebook dict
# ------------------------------------------------------------------------------
def build_notebook(cells: list[dict]) -> dict:
    """
    Wrap the cell list in a valid notebook dict with Google Colab
    compatible metadata and Python 3 kernel information.
    """
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "toc_visible": True,
                "collapsed_sections": [],
                "name": OUTPUT_NB_FILE.name,
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "cells": cells,
    }


# ------------------------------------------------------------------------------
# SAVE NOTEBOOK
# ------------------------------------------------------------------------------
def save_notebook(notebook: dict, output_path: Path) -> None:
    """
    Save the notebook dictionary to disk.
    Uses nbformat.validate() when the library is available for compliance,
    otherwise writes directly with json.dumps.
    """
    try:
        import nbformat                          # noqa: PLC0415
        nb_node = nbformat.from_dict(notebook)
        nbformat.validate(nb_node)
        print("  [+] nbformat validation passed.")
    except ImportError:
        print("  [-] nbformat not installed - skipping validation.")
        print("      Install with: pip install nbformat")
    except Exception as exc:                     # noqa: BLE001
        print(f"  [-] nbformat validation warning: {exc}")

    output_path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("  runnotebook.py  -  .py to .ipynb converter")
    print("=" * 60)

    # 1. Resolve and validate the input file
    py_file = INPUT_PY_FILE
    if not py_file.exists():
        candidates = [
            p for p in Path(__file__).parent.glob("*.py")
            if p.name != Path(__file__).name
        ]
        if not candidates:
            print(f"\n[x] Cannot find input file: {py_file}")
            print("    Place your .py file in the same directory as runnotebook.py")
            print("    and update INPUT_PY_FILE at the top of this script.")
            sys.exit(1)
        py_file = candidates[0]
        print(f"  [i] Input file not specified; using: {py_file.name}")

    print(f"\n  Input  : {py_file}")
    print(f"  Output : {OUTPUT_NB_FILE}\n")

    # 2. Read the source
    source = py_file.read_text(encoding="utf-8")
    print(f"  Read {len(source.splitlines())} lines from {py_file.name}")

    # 3. Split into raw blocks
    blocks = split_into_blocks(source)
    print(f"  Detected {len(blocks)} raw blocks")

    # 4. Convert each block to an nbformat cell dict
    cells = [block_to_cell(b) for b in blocks]

    # 5. Merge consecutive import-only code cells
    cells = merge_orphan_imports(cells)
    print(f"  Produced {len(cells)} cells after merging")

    # 6. Prepend title Markdown cell
    title_md = (
        "# Data Mining Case Study: Loan Approval Prediction & Customer Segmentation\n"
    )
    title_lines = (title_md + "\n").splitlines(keepends=True)
    title_lines[-1] = title_lines[-1].rstrip("\n")
    title_cell = {
        "cell_type": "markdown",
        "id": make_cell_id(),
        "metadata": {},
        "source": title_lines,
    }

    cells = [title_cell] + cells

    # 8. Build the notebook structure
    notebook = build_notebook(cells)

    # 9. Write to disk
    save_notebook(notebook, OUTPUT_NB_FILE)

    # 10. Summary
    code_count = sum(1 for c in cells if c["cell_type"] == "code")
    md_count   = sum(1 for c in cells if c["cell_type"] == "markdown")
    print(f"\n  Cells  : {len(cells)} total  ({md_count} Markdown, {code_count} Code)")
    print(f"\n[+] Notebook saved -> {OUTPUT_NB_FILE}")

if __name__ == "__main__":
    main()
