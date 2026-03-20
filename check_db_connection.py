
import asyncio
import os
from motor.motor_asyncio import AsyncIOMotorClient

MONGO_URI = "mongodb+srv://rajkumarpadhy2006_db_user:vHuvCUuVbheo3vF5@cluster0.eeltwtb.mongodb.net/sentinelx?retryWrites=true&w=majority&appName=Cluster0"

async def check_db():
    print(f"Connecting to: {MONGO_URI.split('@')[-1]}")
    client = AsyncIOMotorClient(MONGO_URI)
    try:
        # The ismaster command is cheap and does not require auth.
        await client.admin.command('ismaster')
        print("✅ MongoDB Connection Successful!")
        
        db = client["sentinelx"]
        cols = await db.list_collection_names()
        print(f"✅ Database 'sentinelx' accessed. Collections: {cols}")
        
    except Exception as e:
        print(f"❌ MongoDB Connection Failed: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    asyncio.run(check_db())
