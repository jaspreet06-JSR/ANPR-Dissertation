import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.live_camera_service import LiveCameraCapacityError


LOGGER = logging.getLogger(__name__)

router = APIRouter(tags=["Live Camera"])


@router.websocket("/api/live/ws")
async def live_camera(websocket: WebSocket):
    service = websocket.app.state.live_camera_service
    await websocket.accept()
    session = None

    try:
        try:
            session = service.create_session()
        except LiveCameraCapacityError:
            await websocket.send_json({
                "type": "error",
                "code": "capacity_full",
                "message": "Live camera session capacity is full.",
            })
            await websocket.close(code=1013)
            return
        except Exception:
            LOGGER.exception("Unable to create a live camera session.")
            await websocket.send_json({
                "type": "error",
                "code": "session_initialization_failed",
                "message": "The live camera session could not be initialized.",
            })
            await websocket.close(code=1011)
            return

        await websocket.send_json(
            service.session_started_message(session)
        )

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            frame_bytes = message.get("bytes")
            if frame_bytes is not None:
                try:
                    response = await asyncio.to_thread(
                        service.process_jpeg,
                        session.session_id,
                        frame_bytes,
                    )
                except Exception:
                    LOGGER.exception(
                        "Live frame processing failed for session %s.",
                        session.session_id,
                    )
                    response = {
                        "type": "frame_error",
                        "code": "processing_failed",
                        "message": (
                            "Frame processing failed. "
                            "The session remains available."
                        ),
                    }
                await websocket.send_json(response)
                continue

            text = message.get("text")
            if text == "stop":
                break

            await websocket.send_json({
                "type": "frame_error",
                "code": "invalid_message",
                "message": "Send binary JPEG frames or the stop command.",
            })
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            service.close_session(session.session_id)
