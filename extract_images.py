import json
import base64
import os

with open("Analysis_project Ipynb.ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

os.makedirs("screenshots", exist_ok=True)

img_count = 0
for i, cell in enumerate(notebook.get("cells", [])):
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        
        # PNG images
        if "image/png" in data:
            img_data = data["image/png"]
            if isinstance(img_data, list):
                img_data = "".join(img_data)
            img_bytes = base64.b64decode(img_data)
            
            # Name based on cell context
            cell_type_hint = "image"
            if i < 12:
                cell_type_hint = "sample_images"
            elif i == 12:
                cell_type_hint = "accuracy_plot"
            elif i > 12:
                cell_type_hint = "loss_plot"
            
            fname = f"screenshots/plot_{img_count+1}_{cell_type_hint}.png"
            with open(fname, "wb") as f2:
                f2.write(img_bytes)
            print(f"Saved: {fname} ({len(img_bytes)} bytes)")
            img_count += 1

print(f"\nTotal images extracted: {img_count}")
