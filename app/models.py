import datetime as dt
from sqlalchemy import Column, Integer, Float, String, DateTime, ForeignKey, Boolean, JSON, Text
from app.db import Base

def now(): return dt.datetime.now(dt.UTC)

class Employee(Base):
    __tablename__ = "employees"
    id = Column(Integer, primary_key=True)
    external_id = Column(String(64), unique=True, index=True, nullable=False)
    gender = Column(String(8))  # audit only, never a model feature
    department = Column(String(32), index=True)
    age = Column(Integer); job_level = Column(Integer); tenure_years = Column(Float)
    monthly_income = Column(Float); overtime = Column(Integer); satisfaction = Column(Integer)
    performance = Column(Integer); years_since_promotion = Column(Float); distance_km = Column(Float)
    num_prev_companies = Column(Integer); training_hours = Column(Float); remote_days = Column(Integer)
    created_at = Column(DateTime(timezone=True), default=now)
    updated_at = Column(DateTime(timezone=True), default=now, onupdate=now)

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id", ondelete="CASCADE"), index=True, nullable=False)
    risk = Column(Float, nullable=False); band = Column(String(8), index=True)
    flagged = Column(Boolean); model_version = Column(String(64))
    drivers = Column(JSON); recommendations = Column(JSON)
    created_at = Column(DateTime(timezone=True), default=now, index=True)

class Intervention(Base):
    __tablename__ = "interventions"
    id = Column(Integer, primary_key=True)
    employee_id = Column(Integer, ForeignKey("employees.id", ondelete="CASCADE"), index=True, nullable=False)
    action = Column(String(128), nullable=False)
    status = Column(String(16), default="proposed", index=True)  # proposed|in_progress|done|dismissed
    owner = Column(String(64)); notes = Column(Text); expected_reduction = Column(Float)
    created_at = Column(DateTime(timezone=True), default=now)
    updated_at = Column(DateTime(timezone=True), default=now, onupdate=now)

class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime(timezone=True), default=now, index=True)
    actor = Column(String(64)); action = Column(String(64)); detail = Column(JSON)
