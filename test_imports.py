import sys
sys.path.insert(0, '.')
import time

print("Testing imports...")

print("1. models.database")
start = time.time()
from models.database import init_db, async_session, Invoice
print(f"   ✅ OK ({time.time()-start:.2f}s)")

print("2. services.etl_service")
start = time.time()
from services.etl_service import ETLService
print(f"   ✅ OK ({time.time()-start:.2f}s)")

print("3. services.rag_service")
start = time.time()
from services.rag_service import RAGService
print(f"   ✅ OK ({time.time()-start:.2f}s)")

print("4. agents.audit_agent")
start = time.time()
from agents.audit_agent import AuditAgent
print(f"   ✅ OK ({time.time()-start:.2f}s)")

print("\n✅ All imports successful!")
