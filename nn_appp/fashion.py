import io
import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import   HTTPException,UploadFile , File , APIRouter , Depends
from PIL import Image
fashion_router = APIRouter(prefix='/fashion' , tags=['Fashion'])
from nn_appp.db.database import SessionLocal
from sqlalchemy.orm import Session
from nn_appp.db.models import  Fashion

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
        nn.Conv2d(1 ,16 , kernel_size=3 , padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14 , 64),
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
model.load_state_dict(torch.load('model(2).pth', map_location=device))
model.to(device)
model.eval()
classes =  ['T-shirt/top','Trouser','Pullover','Dress','Coat' , 'Sandal','Shirt','Sneaker','Bag','Ankle boot']
@fashion_router.post('/image/')
async def fashion_check(file : UploadFile = File(...),db : Session = Depends(get_db)):
    try:
        image = await file.read()
        if not image:
            raise HTTPException(status_code=400 , detail='фото не найден')

        img_open = Image.open(io.BytesIO(image))
        img_ten = transform(img_open).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_ten)
            pred = y_pred.argmax(dim =1).item()

        db_fashion = Fashion(image=image, answer=pred, label=classes[pred])
        db.add(db_fashion)
        db.commit()
        db.refresh(db_fashion)
        return {
            'class' : classes[pred]

        }

    except HTTPException as e:
        raise HTTPException(status_code=400 , detail=str(e))




