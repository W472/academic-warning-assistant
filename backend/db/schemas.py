# -*- coding: utf-8 -*-
# 数据库表结构定义（SQLAlchemy 模型）。
# 表：student、question、interaction、mastery_snapshot、warning_record、kp_prerequisite。
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text

from backend.db.database import Base


class Student(Base):
    __tablename__ = "student"
    id = Column(String(32), primary_key=True)
    name = Column(String(64))
    class_id = Column(String(32), index=True)
    major = Column(String(64), index=True)


class Question(Base):
    __tablename__ = "question"
    id = Column(String(32), primary_key=True)
    knowledge_point = Column(String(64), index=True)
    difficulty = Column(String(16))  # basic / consolidation / challenge
    content = Column(Text)


class Interaction(Base):
    __tablename__ = "interaction"
    id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(String(32), ForeignKey("student.id"), index=True)
    question_id = Column(String(32), ForeignKey("question.id"))
    knowledge_point = Column(String(64))
    correct = Column(Integer)
    duration_sec = Column(Float)
    submitted_at = Column(DateTime, index=True)


class MasterySnapshot(Base):
    __tablename__ = "mastery_snapshot"
    id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(String(32), index=True)
    knowledge_point = Column(String(64))
    mastery = Column(Float)
    confidence = Column(Float)
    updated_at = Column(DateTime, index=True)


class WarningRecord(Base):
    __tablename__ = "warning_record"
    id = Column(Integer, primary_key=True, autoincrement=True)
    student_id = Column(String(32), index=True)
    risk_proba = Column(Float)
    level = Column(String(16))  # high / medium / low
    shap_json = Column(Text)
    created_at = Column(DateTime, index=True)


class KPPrerequisite(Base):
    __tablename__ = "kp_prerequisite"
    post_kp = Column(String(64), primary_key=True)
    pre_kp = Column(String(64), primary_key=True)
