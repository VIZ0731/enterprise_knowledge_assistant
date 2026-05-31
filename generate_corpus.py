import requests
import os

os.makedirs("data", exist_ok=True)

headers = {"User-Agent": "EnterpriseKnowledgeBot/1.0 (example@example.com)"}

for i in range(30):
    resp = requests.get("https://en.wikipedia.org/api/rest_v1/page/random/summary", headers=headers)
    if resp.status_code == 200:
        data = resp.json()
        title = data["title"].replace("/", "_")
        content = f"# {title}\n\n{data.get('extract', 'No content.')}"
        filename = f"data/wiki_{i+1}_{title[:30]}.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved: {title}")
    else:
        print(f"Failed {i}: {resp.status_code}")