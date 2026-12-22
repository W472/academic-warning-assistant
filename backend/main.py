# -*- coding: utf-8 -*-
# FastAPI 入口：挂载学生端 / 教师端 / 管理者端 / 鉴权路由，配置 CORS 与统一错误处理。
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api import admin, auth, student, teacher
from backend.config import config
from backend.utils.logger import get_logger

logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时一次性加载模型并预热聚合缓存（03_系统设计.md：模型启动时一次性加载）
    from backend.inference.predictor import Predictor
    try:
        predictor = Predictor.instance()
        predictor.warmup()
    except Exception as exc:
        logger.warning("模型预热失败，接口将按需计算: %s", exc)
    yield


app = FastAPI(title="高校智能学习助手", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/api/auth", tags=["鉴权"])
app.include_router(student.router, prefix="/api/student", tags=["学生端"])
app.include_router(teacher.router, prefix="/api/teacher", tags=["教师端"])
app.include_router(admin.router, prefix="/api/admin", tags=["管理者端"])


# ---------------- 统一错误处理 ----------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code,
                        content={"code": exc.status_code, "message": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(x) for x in e.get("loc", [])),
               "message": e.get("msg", "")} for e in exc.errors()]
    return JSONResponse(status_code=422,
                        content={"code": 422, "message": "参数校验失败", "errors": errors})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception("未处理异常: %s", exc)
    return JSONResponse(status_code=500,
                        content={"code": 500, "message": "服务器内部错误", "detail": str(exc)})


@app.get("/api/health")
def health():
    from backend.inference.predictor import Predictor
    try:
        mode = Predictor.instance().model_mode
    except Exception:
        mode = {"kt": "unknown", "warning": "unknown"}
    return {"status": "ok", "inference_ms_budget": config.INFERENCE_MS,
            "page_load_ms_budget": config.PAGE_LOAD_MS, "model_mode": mode}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=config.HOST, port=config.PORT, reload=True)
