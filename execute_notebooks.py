"""Execute each generated notebook with nbclient and persist outputs."""
import os
import nbformat
from nbclient import NotebookClient

BASE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOKS = [
    "Task1_Iris_Classification.ipynb",
    "Task2_Unemployment_Analysis.ipynb",
    "Task3_Car_Price_Prediction.ipynb",
    "Task4_Sales_Prediction.ipynb",
]

for nb_name in NOTEBOOKS:
    path = os.path.join(BASE, nb_name)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": BASE}})
    client.execute()
    nbformat.write(nb, path)
    # Check for any error outputs
    errors = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors += 1
                print(f"  ERROR in {nb_name}: {out.get('ename')}")
    print(f"[ok] executed {nb_name}: {len(nb.cells)} cells, {errors} errors")
    if errors:
        raise SystemExit(1)

print("All notebooks executed successfully with persisted outputs.")
