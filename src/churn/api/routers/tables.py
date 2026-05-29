from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text, inspect

from churn.db.session import get_db
from churn.api.schemas import TableQueryRequest

router = APIRouter(prefix="/api/tables", tags=["tables"])

ALLOWED_TABLES = {"customer_data", "training_jobs", "training_runs", "inference_logs", "clients"}


@router.get("")
async def list_tables():
    return {"tables": sorted(ALLOWED_TABLES)}


@router.get("/{table_name}")
async def read_table(
    table_name: str,
    limit: int = Query(100, le=1000),
    offset: int = Query(0),
    db: AsyncSession = Depends(get_db),
):
    if table_name not in ALLOWED_TABLES:
        raise HTTPException(404, f"Table '{table_name}' not found")

    try:
        count_result = await db.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        total = count_result.scalar()

        result = await db.execute(
            text(f"SELECT * FROM {table_name} ORDER BY id DESC LIMIT :limit OFFSET :offset"),
            {"limit": limit, "offset": offset},
        )
        rows = result.fetchall()
        keys = list(result.keys())
    except Exception as e:
        raise HTTPException(500, f"Query failed: {e}")

    return {
        "table": table_name,
        "total": total,
        "offset": offset,
        "limit": limit,
        "columns": keys,
        "rows": [dict(zip(keys, row)) for row in rows],
    }


@router.post("/query")
async def run_query(req: TableQueryRequest, db: AsyncSession = Depends(get_db)):
    sql = req.sql.strip()
    if not sql.lower().startswith("select"):
        raise HTTPException(400, "Only SELECT queries are allowed")

    try:
        count_result = await db.execute(text(f"SELECT COUNT(*) FROM ({sql}) AS _cnt"))
        total = count_result.scalar()

        paged_result = await db.execute(
            text(f"{sql} LIMIT :lim OFFSET :off"),
            {"lim": req.limit, "off": req.offset},
        )
        rows = paged_result.fetchall()
        keys = list(paged_result.keys())
    except Exception as e:
        raise HTTPException(400, f"Query error: {e}")

    return {
        "columns": keys,
        "rows": [dict(zip(keys, row)) for row in rows],
        "count": len(rows),
        "total": total,
    }
