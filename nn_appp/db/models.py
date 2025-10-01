from .database import Base
from sqlalchemy.orm import Mapped, mapped_column
from typing import  Optional
from sqlalchemy import String ,Integer
class MnistModel(Base):
    __tablename__ = 'mnist'

    id : Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image : Mapped[str] = mapped_column(String)
    answer : Mapped[int] = mapped_column(Integer)

class Fashion(Base):
    __tablename__ = 'fashion'

    id : Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image : Mapped[str] = mapped_column(String)
    answer : Mapped[str] = mapped_column(String)
    label : Mapped[str] = mapped_column(String)

class Cifar(Base):
    __tablename__ = 'cifar'

    id : Mapped[int] = mapped_column(Integer, autoincrement=True, primary_key=True)
    image : Mapped[str] = mapped_column(String)
    answer : Mapped[str] = mapped_column(String)
    label : Mapped[str] = mapped_column(String)