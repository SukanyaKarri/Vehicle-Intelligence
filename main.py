from fastapi import FastAPI
from api.routes import router
from api.routes2_new_classes import router as exp_router
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from api.UI_chat_interface import router as chat_router

#  CREATE APP FIRST
app = FastAPI(title="Vehicle Damage API")

# THEN include routers
app.include_router(router)
app.include_router(exp_router)
app.include_router(chat_router)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Root redirect
@app.get("/")
def home():
    return RedirectResponse(url="/docs")

# Health endpoint for ALB / load balancer checks
@app.get("/health")
def health():
    return {"status": "ok"}
