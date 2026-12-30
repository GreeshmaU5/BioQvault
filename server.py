from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from cloud import test_search
from config import BioQvaultConfig
from owner import generate_index
from pkg import key_extract, setup
from user import generate_trapdoor

ModeType = Literal["baseline_lwe", "ring_lwe"]

GLOBAL_OMEGA: dict | None = None
GLOBAL_MSK: dict | None = None
INDEX_STORE: List[dict] = []


def _init_system(mode: ModeType, sk_idx: str | None = None) -> None:
    global GLOBAL_OMEGA, GLOBAL_MSK, INDEX_STORE
    effective_sk = sk_idx if sk_idx else os.getenv("BIOQVAULT_SK_IDX", "bioqvault_secret_idx_key")
    cfg = BioQvaultConfig(mode=mode, sk_idx=effective_sk)
    GLOBAL_OMEGA, GLOBAL_MSK = setup(cfg)
    INDEX_STORE = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    env_mode = os.getenv("BIOQVAULT_MODE", "ring_lwe").strip().lower()
    initial_mode: ModeType = "baseline_lwe" if env_mode == "baseline_lwe" else "ring_lwe"
    _init_system(initial_mode)
    yield


app = FastAPI(title="bioQvault API", version="1.1.0", lifespan=lifespan)


class ModeRequest(BaseModel):
    mode: ModeType
    sk_idx: str | None = Field(default=None, min_length=1)


class IndexRequest(BaseModel):
    owner_bid: List[str]
    keywords: List[str]


class SearchRequest(BaseModel):
    user_bid: List[str]
    keywords: List[str]


@app.get("/")
def health() -> dict:
    active_mode = GLOBAL_OMEGA["cfg"].mode if GLOBAL_OMEGA else None
    return {
        "status": "ok",
        "mode": active_mode,
        "stored_indexes": len(INDEX_STORE),
    }


@app.post("/mode")
def switch_mode(req: ModeRequest) -> dict:
    _init_system(req.mode, sk_idx=req.sk_idx)
    return {
        "message": "Mode updated (index store reset for mode compatibility)",
        "mode": GLOBAL_OMEGA["cfg"].mode,
        "stored_indexes": len(INDEX_STORE),
    }


@app.post("/index")
def create_index(req: IndexRequest) -> dict:
    if GLOBAL_OMEGA is None:
        raise HTTPException(status_code=500, detail="System not initialized")
    ct = generate_index(GLOBAL_OMEGA, req.keywords, req.owner_bid)
    INDEX_STORE.append(ct)
    return {
        "message": "Index created",
        "mode": GLOBAL_OMEGA["cfg"].mode,
        "total_indexes": len(INDEX_STORE),
    }


@app.post("/search")
def search_indexes(req: SearchRequest) -> dict:
    if GLOBAL_OMEGA is None or GLOBAL_MSK is None:
        raise HTTPException(status_code=500, detail="System not initialized")
    t_bid = key_extract(GLOBAL_OMEGA, GLOBAL_MSK, req.user_bid)
    td = generate_trapdoor(GLOBAL_OMEGA, t_bid, req.keywords, req.user_bid)

    results = []
    for idx, ct in enumerate(INDEX_STORE):
        matched, info = test_search(GLOBAL_OMEGA, ct, td)
        results.append({"record_id": idx, "matched": matched, "detail": info})
    return {
        "mode": GLOBAL_OMEGA["cfg"].mode,
        "results": results,
    }
