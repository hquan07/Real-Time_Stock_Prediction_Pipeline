"""EOD research keeps streaming closed until its Gold contract is integrated."""

from fastapi import APIRouter, WebSocket

router = APIRouter()


@router.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.close(code=1008, reason="Use /api/v1/stock/{ticker} for EOD research data")
