import os


os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"
os.environ["LLM_API_KEY"] = "test-api-key"
os.environ["LLM_BASE_URL"] = "http://127.0.0.1:9/v1"
