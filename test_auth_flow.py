import asyncio
from httpx import AsyncClient, ASGITransport
from api.main import app

async def test_auth_flow():
    # 1. Register a new user
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        req_data = {"email": "applicant@test.com", "password": "securepassword", "role": "applicant"}
        response = await ac.post("/auth/register", json=req_data)
        
        # If it returns 400 because it exists from a previous bad run, that's fine for this test script flow
        if response.status_code == 201:
            print("Registration Successful")
            assert "id" in response.json()
        elif response.status_code == 400:
            print("User already registered, continuing to login...")
            
        # 2. Login User
        login_data = {"username": "applicant@test.com", "password": "securepassword"}
        response = await ac.post("/auth/login", data=login_data)
        
        assert response.status_code == 200, f"Login failed: {response.text}"
        token = response.json()["access_token"]
        print("Login Successful, got Token")
        
        # 3. Test /me endpoint
        response = await ac.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200, f"Me endpoint failed: {response.text}"
        assert response.json()["email"] == "applicant@test.com"
        print("Get /me Successful")
        print("All Auth routes work as expected!")

if __name__ == "__main__":
    asyncio.run(test_auth_flow())
