"""Bounded synchronous import registration; training admission stays on orders."""

from pathlib import Path

from fastapi import APIRouter, Request

from dsnnml.service.errors import ApiHTTPException
from dsnnml.service.onnx_import_schemas import OnnxInitializationCreate, OnnxInitializationRecord
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.service.schemas import ApiErrorResponse
from dsnnml.training.onnx_import import OnnxImportError

router = APIRouter(prefix="/onnx-initializations", tags=["受控ONNX初始化"],
    responses={422: {"model": ApiErrorResponse}, 404: {"model": ApiErrorResponse}, 503: {"model": ApiErrorResponse}})


def _store(request):
    return OnnxInitializationStore(request.app.state.manager.jobs_dir / ".onnx-initializations")


@router.post("", status_code=201, response_model=OnnxInitializationRecord, summary="验证并登记受控CNN初始化制品",
    description="同步有界CPU验证及两行一步探针；不创建Job。默认无包装网格CNN，可选择fixed_source_constants保留源固定统计；展平源另须显式source_input_layout=flat_channel_first_c_order，仅受控单Reshape，不推断布局或原训练目标。每次成功新建登记，非幂等；不支持任意ONNX、GPU或网络下载。")
def create_initialization(body: OnnxInitializationCreate, request: Request):
    path = Path(body.source_path)
    if not path.is_absolute() or body.source_path.startswith(("\\\\", "//")):
        raise ApiHTTPException(422, "ONNX_SOURCE_INVALID", "原ONNX须为绝对本地文件，不接受URL或网络共享。", field="source_path")
    try:
        result = _store(request).create(path, body.source_sha256, target=body.target, training_probe=body.training_probe,
                                      normalization_wrapper=body.normalization == "fixed_source_constants",
                                      flattened_input=body.source_input_layout == "flat_channel_first_c_order")
        return OnnxInitializationRecord.model_validate(result)
    except OnnxImportError as exc:
        raise ApiHTTPException(503 if exc.code == "ONNX_PREVIEW_BUSY" else 422, exc.code,
                               exc.description_zh, retryable=exc.code == "ONNX_PREVIEW_BUSY") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(422, "ONNX_INITIALIZATION_INVALID", "无法验证或发布初始化制品。") from exc


@router.get("/{artifact_id}", response_model=OnnxInitializationRecord, summary="查询已登记的初始化制品")
def get_initialization(artifact_id: str, request: Request):
    try:
        return OnnxInitializationRecord.model_validate(_store(request).get(artifact_id))
    except FileNotFoundError as exc:
        raise ApiHTTPException(404, "ONNX_INITIALIZATION_NOT_FOUND", "初始化制品或登记不存在。") from exc
    except (ValueError, OSError) as exc:
        raise ApiHTTPException(422, "ONNX_INITIALIZATION_INVALID", "初始化登记或制品校验失败。") from exc
