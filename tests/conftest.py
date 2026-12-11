import os, sys, pytest
sys.path.insert(0, "src"); sys.path.insert(0, ".")
os.environ["DATABASE_URL"] = "sqlite:///./test.db"; os.environ.pop("API_KEY", None)

@pytest.fixture(scope="session", autouse=True)
def model():
    if not os.path.exists("models/model.joblib"):
        from app.train import main; main()
