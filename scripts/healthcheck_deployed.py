import requests
import sys

# Target Deployed URL
URL = "https://finaccess-api.onrender.com/health"

try:
    print(f"Checking health of {URL}...")
    response = requests.get(URL, timeout=10)
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ SUCCESS: API is ONLINE")
        print(f"Status: {data.get('status')}")
        print(f"Timestamp: {data.get('timestamp')}")
        print(f"Models Loaded: {data.get('models_loaded')}")
        sys.exit(0)
    else:
        print(f"❌ ERROR: Received status code {response.status_code}")
        print(f"Response: {response.text}")
        sys.exit(1)
        
except requests.exceptions.ConnectionError:
    print(f"❌ ERROR: Cannot connect to API server. Is it running?")
    sys.exit(1)
except requests.exceptions.Timeout:
    print(f"❌ ERROR: Request to {URL} timed out. This may happen if the Render instance is waking up from inactivity.")
    print("Wait 30-60 seconds and try again.")
    sys.exit(1)
except Exception as e:
    print(f"❌ ERROR: An unexpected error occurred: {e}")
    sys.exit(1)
