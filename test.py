import requests

headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer b71eaea4d0bb341dc4f0eac75c0a841aeeb51924c41615474b727f251f680964"
}

payload = {
    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf",
    "questions": [
        "What is the waiting period for cataract surgery?",
        "Does this policy cover maternity expenses?"
    ]
}

response = requests.post("http://127.0.0.1:8000/hackrx/run", json=payload, headers=headers)

print(response.status_code)
print(response.text)  # Show error if any

# Only try parsing answers if successful
if response.status_code == 200 and "answers" in response.json():
    print("Answers:\n--------")
    for ans in response.json()["answers"]:
        print("-", ans)
else:
    print("❌ API failed. Check above for details.")
