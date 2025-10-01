from fastapi import FastAPI
import uvicorn
from nn_appp import mnist  , cifar10, fashion

nn_app = FastAPI()
nn_app.include_router(mnist.mnist_router)
nn_app.include_router(cifar10.cifar_router)
nn_app.include_router(fashion.fashion_router)

if __name__ == '__main__':
    uvicorn.run(nn_app , host='127.0.0.1' ,port=8000)