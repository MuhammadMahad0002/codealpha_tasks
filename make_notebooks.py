"""
Convert each task .py script into a clean Jupyter notebook (.ipynb).

Split rules:
  - standalone comment blocks and module docstrings become markdown cells;
  - everything else becomes code cells.
"""
import os
import re
import nbformat as nbf

BASE = os.path.dirname(os.path.abspath(__file__))

CONFIG = [
    ("task1_iris_classification.py", "Task1_Iris_Classification.ipynb"),
    ("task2_unemployment_analysis.py", "Task2_Unemployment_Analysis.ipynb"),
    ("task3_car_price_prediction.py", "Task3_Car_Price_Prediction.ipynb"),
    ("task4_sales_prediction.py", "Task4_Sales_Prediction.ipynb"),
]


def comment_block_to_markdown(block_lines):
    """Turn a list of raw comment lines into clean markdown text."""
    md_lines = []
    for ln in block_lines:
        text = ln.lstrip("#").rstrip()
        # skip pure separator lines (====== / -----) with no content
        if text and set(text) <= set("=-") and len(text) > 2:
            continue
        md_lines.append(text)
    return "\n".join(md_lines).strip()


def py_to_ipynb(py_path, ipynb_path):
    with open(py_path, "r", encoding="utf-8-sig") as fh:
        source = fh.read()

    lines = source.splitlines()

    # Extract the module docstring (first triple-quoted block) -> markdown
    docstring_md = None
    if lines and (lines[0].strip().startswith('"""') or lines[0].strip().startswith("'''")):
        marker = lines[0].strip()[:3]
        doc_lines = [lines[0].replace(marker, "", 1)]
        i = 1
        while i < len(lines) and marker not in lines[i]:
            doc_lines.append(lines[i])
            i += 1
        if i < len(lines):
            doc_lines.append(lines[i].replace(marker, "", 1))
        docstring_md = "\n".join(doc_lines).strip()
        lines = lines[i + 1:]

    cells = []
    if docstring_md:
        cells.append(nbf.v4.new_markdown_cell(source=docstring_md))

    pending_comments = []
    code_buffer = []

    def flush_comments():
        nonlocal pending_comments
        if pending_comments:
            md = comment_block_to_markdown(pending_comments)
            if md:
                cells.append(nbf.v4.new_markdown_cell(source=md))
            pending_comments = []

    def flush_code():
        nonlocal code_buffer
        if code_buffer:
            cells.append(nbf.v4.new_code_cell(source="\n".join(code_buffer)))
            code_buffer = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            # Only promote comment blocks at column 0 (top-level) to markdown.
            # Indented comments belong to the surrounding code block.
            if line.startswith("#"):
                if code_buffer:
                    flush_code()
                pending_comments.append(line)
            else:
                code_buffer.append(line)
            continue
        if pending_comments:
            flush_comments()
        code_buffer.append(line)

    flush_comments()
    flush_code()

    # --- Notebook niceties -------------------------------------------------
    # 1) Bind the inline matplotlib backend on the first code cell.
    for cell in cells:
        if cell.cell_type == "code":
            cell.source = "%matplotlib inline\n" + cell.source
            break

    # 2) Cells that save a plot should also render it inline.
    #    The original scripts close the figure right after saving, so we
    #    inject plt.show() BEFORE the close to let the inline backend draw.
    for cell in cells:
        if cell.cell_type == "code" and "savefig" in cell.source:
            src = cell.source
            # preserve the existing indentation of each plt.close() call
            src = re.sub(r"^(\s*)plt\.close\(\)",
                         r"\1plt.show()\n\1plt.close()",
                         src, flags=re.MULTILINE)
            cell.source = src.rstrip() + "\n"

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    }

    with open(ipynb_path, "w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    print(f"[ok] {py_path} -> {ipynb_path}  ({len(cells)} cells)")


if __name__ == "__main__":
    for script, notebook in CONFIG:
        py_path = os.path.join(BASE, script)
        ipynb_path = os.path.join(BASE, notebook)
        if not os.path.exists(py_path):
            print(f"[skip] missing {py_path}")
            continue
        py_to_ipynb(py_path, ipynb_path)
