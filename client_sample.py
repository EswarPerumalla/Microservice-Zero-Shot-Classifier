import requests
import json

def test_classify():
    url = "http://localhost:8000/classify"
    payload = {
        "text": "The new movie was an absolute masterpiece with incredible acting and a gripping plot.",
        "labels": ["cinema", "politics", "sports", "technology"],
        "multi_label": False
    }
    
    print(f"Sending request to {url}...")
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        result = response.json()
        
        print("\nClassification Result:")
        print(f"Text: {result['sequence']}")
        print("-" * 30)
        for label, score in zip(result['labels'], result['scores']):
            print(f"{label}: {score:.4f}")
            
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")

def test_health():
    url = "http://localhost:8000/health"
    print(f"\nChecking health at {url}...")
    try:
        response = requests.get(url)
        print(f"Status: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Note: Ensure the server is running before executing this script
    test_health()
    test_classify()
