import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
import sys
from contextlib import asynccontextmanager

# Load .env from project root (parent of backend/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# Add project root to path for imports
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional
from models.database import init_db, async_session, Invoice
from services.etl_service import ETLService
from services.rag_service import RAGService
from agents.audit_agent import AuditAgent
from langchain_core.messages import HumanMessage

# Global instances
etl_service = ETLService()
rag_service = RAGService()
audit_agent_graph = None
_db_initialized = False
_agent_initialized = False

class QueryRequest(BaseModel):
    query: str
    thread_id: str = "default"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global _db_initialized, _agent_initialized
    print("🚀 Initializing database...")
    await init_db()
    _db_initialized = True
    
    print("📊 Loading data into database...")
    # Load mock data if empty
    async with async_session() as session:
        from sqlalchemy import select, func
        result = await session.execute(select(func.count()).select_from(Invoice))
        count = result.scalar()
        if count == 0:
            import pandas as pd
            csv_path = _PROJECT_ROOT / "data" / "invoice_summary.csv"
            if csv_path.exists():
                df = pd.read_csv(str(csv_path))
                for _, row in df.iterrows():
                    inv = Invoice(
                        invoice_id=row['invoice_id'],
                        vendor=row['vendor'],
                        amount=row['amount'],
                        date=row['date'],
                        status=row.get('status', 'Pending'),
                        due_date=row.get('due_date'),
                        payment_terms=row.get('payment_terms'),
                        po_number=row.get('po_number'),
                        category=row.get('category'),
                        department=row.get('department'),
                        subtotal=row.get('subtotal'),
                        tax_rate=row.get('tax_rate'),
                        tax_amount=row.get('tax_amount'),
                        approval_status=row.get('approval_status', row.get('status', 'Pending')),
                        notes=row.get('notes')
                    )
                    session.add(inv)
                await session.commit()
                print(f"✅ Loaded {len(df)} invoices into database")
    
    print("🤖 Initializing AI agent...")
    global audit_agent_graph
    agent_instance = AuditAgent(rag_service, async_session)
    audit_agent_graph = agent_instance.build_graph()
    _agent_initialized = True
    
    print("✅ Server ready!")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down...")

app = FastAPI(
    title="Accounting AI Auditor API",
    lifespan=lifespan
)

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "db_initialized": _db_initialized,
        "agent_initialized": _agent_initialized
    }

@app.post("/query")
async def query_agent(request: QueryRequest):
    if not audit_agent_graph:
        return {"error": "Agent not initialized yet. Please try again."}
    
    initial_state = {
        "messages": [HumanMessage(content=request.query)],
        "context": "",
        "sql_results": "",
        "next_action": "",
        "route_path": []
    }
    
    result = await audit_agent_graph.ainvoke(initial_state)
    return {"response": result["messages"][-1].content}

@app.post("/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    uploads_dir = _PROJECT_ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.filename
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    
    background_tasks.add_task(process_new_file, str(file_path))
    return {"message": f"File {file.filename} uploaded and processing started."}

async def process_new_file(file_path: str):
    if file_path.endswith(".pdf"):
        chunks = await etl_service.process_pdf(file_path)
    elif file_path.endswith(".md"):
        chunks = await etl_service.process_markdown(file_path)
    else:
        return
        
    if chunks:
        await rag_service.add_documents(chunks)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
