from __future__ import annotations

from typing import Any

from app.services.supabase.client import get_supabase


async def insert(table: str, row: dict[str, Any]) -> dict[str, Any]:
    db = await get_supabase()
    result = await db.table(table).insert(row).execute()
    if not result.data:
        raise RuntimeError(f"Supabase insert into {table} returned no data")
    return result.data[0]


async def update(table: str, row_id: str, values: dict[str, Any]) -> dict[str, Any]:
    db = await get_supabase()
    result = await db.table(table).update(values).eq("id", row_id).execute()
    if not result.data:
        raise RuntimeError(f"Supabase update on {table} returned no data")
    return result.data[0]
