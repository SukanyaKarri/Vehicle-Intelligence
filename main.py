from fastapi import FastAPI
from api.routes import router
from fastapi.responses import RedirectResponse

app=FastAPI()
app.include_router(router)

@app.get("/")
def home():
    return RedirectResponse(url="/docs")

from fastapi import FastAPI
from api.routes import router
from fastapi.responses import RedirectResponse

app=FastAPI(title="Vehicle Damage API")

#include router
app.include_router(router)

@app.get("/")
def home():
    return RedirectResponse(url='/docs')

