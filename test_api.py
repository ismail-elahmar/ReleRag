
import requests

url = "https://api.stackexchange.com/2.3/questions"

params = {
    "site": "stackoverflow",
    "tagged": "machine-learning",
    "sort": "votes",
    "order": "desc",
    "pagesize": 10,
    "filter": "default"
}

response = requests.get(url, params=params)

print("Status :", response.status_code)

if response.status_code == 200:
    data = response.json()

    for q in data["items"]:
        print("\nTitle :", q["title"])
        print("Score :", q["score"])
        print("Link :", q["link"])
else:
    print(response.text)
