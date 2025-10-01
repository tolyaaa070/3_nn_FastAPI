from fastapi import HTTPException, Depends,File, UploadFile ,APIRouter
import  torch.nn as nn
import io
import torch
from nn_appp.db.database import SessionLocal
from torchvision import datasets , transforms
from PIL import Image
from sqlalchemy.orm import Session
from nn_appp.db.models  import MnistModel

mnist_router = APIRouter(prefix='/mnist' , tags=['Mnist'])

async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1 , 16 , kernel_size=3 , padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16* 14 * 14 , 64),
        nn.ReLU(),
        nn.Linear(64 ,10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28,28)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()

@mnist_router.post('/image/')
async def mnist_check(file : UploadFile = File(...),db: Session = Depends(get_db)):
    try:
        image = await file.read()
        if not image:
            raise HTTPException(status_code=400 , detail='файл не найден')

        image_open = Image.open(io.BytesIO(image))
        image_ten = transform(image_open).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(image_ten)
            pred = y_pred.argmax(dim=1).item()

        db_mnist = MnistModel(image =image,answer=pred)
        db.add(db_mnist)
        db.commit()
        db.refresh(db_mnist)

        return {"answer": pred}

    except Exception as e:
        raise HTTPException(status_code=500 , detail=str(e))



