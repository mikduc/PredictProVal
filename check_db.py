import asyncio
from sqlalchemy import text
from predictproval.db.session import engine


async def check():
    async with engine.connect() as conn:
        tables = await conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")
        )
        names = [row[0] for row in tables]
    for name in names:
        async with engine.connect() as conn:
            cnt = await conn.scalar(text(f"SELECT COUNT(*) FROM {name}"))
            print(f"  {name}: {cnt}")


asyncio.run(check())
