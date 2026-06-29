import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def main():
    form_files = ["00836816.json", "00920294.json", "00922237.json"]
    for file_name in form_files:
        path = os.path.join("data/answers/form", file_name)
        if not os.path.exists(path):
            print(f"{path} not found.")
            continue
        print(f"\n==================== Original: {file_name} ====================")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # form is a list of dicts
        form_list = data.get("form", [])
        print(f"Total blocks: {len(form_list)}")
        for idx, item in enumerate(form_list):
            text = item.get("text", "")
            label = item.get("label", "")
            print(f"  {idx:02d}: text='{text}' | label='{label}'")

if __name__ == "__main__":
    main()
