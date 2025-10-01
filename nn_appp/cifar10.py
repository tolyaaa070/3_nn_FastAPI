import torch
from fastapi import  HTTPException, File ,UploadFile,APIRouter , Depends
import io
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from nn_appp.db.models import Cifar
from nn_appp.db.database import SessionLocal

cifar_router = APIRouter(prefix='/cifar' , tags=['Cifar'])

from sqlalchemy.orm import Session
async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CifarCheck(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32 ,64 , kernel_size = 3 , padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64 , 128 , kernel_size=3 ,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128*4*4 , 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
  def forward(self, image):
    image = self.first(image)
    image =self.second(image)
    return image

transforms = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CifarCheck()
model.load_state_dict(torch.load('model (3).pth', map_location=device))
model.to(device)
model.eval()

classes = ['airplane',
 'automobile',
 'bird',
 'cat',
 'deer',
 'dog',
 'frog',
 'horse',
 'ship',
 'truck']

@cifar_router.post('/image/')
async def cifar_check(file : UploadFile = File(...), db : Session = Depends(get_db)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400 , detail='файл не найден')

        img_open = Image.open(io.BytesIO(data))
        img_ten = transforms(img_open).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_ten)
            pred = y_pred.argmax(dim =1 ).item()

            db_cifar= Cifar(image = data,answer=pred , label = classes[pred])
            db.add(db_cifar)
            db.commit()
            db.refresh(db_cifar)

            return {'answer' : classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500 , detail=str(e))
