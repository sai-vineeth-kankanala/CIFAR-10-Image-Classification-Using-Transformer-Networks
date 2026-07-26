import json
import re

with open("Analysis_project Ipynb.ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

py_lines = []
py_lines.append("#!/usr/bin/env python")
py_lines.append("# -*- coding: utf-8 -*-")
py_lines.append("\n")

plot_counter = 1

for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        source_lines = cell.get("source", [])
        clean_lines = []
        for line in source_lines:
            # Skip pip installs
            if line.strip().startswith("!pip") or line.strip().startswith("pip install"):
                continue
            # Replace plt.show() with plt.savefig() so the script runs headless and saves figures
            if "plt.show()" in line:
                indent = line[:line.find("plt.show()")]
                line = f"{indent}plt.savefig('plot_{plot_counter}.png', bbox_inches='tight')\n{indent}plt.close()\n"
                plot_counter += 1
            clean_lines.append(line)
        
        py_lines.append("".join(clean_lines))
        py_lines.append("\n\n")

with open("run_project.py", "w", encoding="utf-8") as f:
    f.write("".join(py_lines))

print("Conversion complete! Created 'run_project.py'.")
