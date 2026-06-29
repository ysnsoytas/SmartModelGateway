import os

def main():
    for root, dirs, files in os.walk("."):
        if ".venv" in root or "__pycache__" in root or ".git" in root:
            continue
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                if "answers" in content.lower() or "ans_path" in content.lower() or "ground_truth" in content.lower():
                    print(f"File: {path} has reference.")

if __name__ == "__main__":
    main()
