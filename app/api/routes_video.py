from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from app.services.video_job_service import (
    VideoInputError,
    VideoJobConflict,
    VideoJobNotFound,
)


router = APIRouter(
    prefix="/api/video/jobs",
    tags=["Video ANPR"],
)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
):
    try:
        return await request.app.state.video_job_service.submit_upload(file)
    except VideoInputError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=error.detail,
        ) from error
    finally:
        await file.close()


@router.get("/{job_id}")
def get_video_job_status(
    job_id: str,
    request: Request,
):
    try:
        return request.app.state.video_job_service.get_status(job_id)
    except VideoJobNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video job not found.",
        ) from error


@router.get("/{job_id}/results")
def get_video_job_results(
    job_id: str,
    request: Request,
):
    try:
        return request.app.state.video_job_service.get_result(job_id)
    except VideoJobNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video job not found.",
        ) from error
    except VideoJobConflict as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@router.get("/{job_id}/video")
def get_annotated_video(
    job_id: str,
    request: Request,
):
    try:
        video_path = request.app.state.video_job_service.get_video_path(
            job_id
        )
    except VideoJobNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video job not found.",
        ) from error
    except VideoJobConflict as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error

    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"{job_id}.mp4",
    )


@router.delete("/{job_id}", status_code=status.HTTP_202_ACCEPTED)
def cancel_video_job(
    job_id: str,
    request: Request,
):
    try:
        return request.app.state.video_job_service.cancel_job(job_id)
    except VideoJobNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video job not found.",
        ) from error
