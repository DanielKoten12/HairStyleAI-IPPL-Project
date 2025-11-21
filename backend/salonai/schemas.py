from pydantic import BaseModel
from typing import List, Tuple, Dict, Optional

Point = Tuple[int, int]
Box = Tuple[int, int, int, int]

class AnalyzeResult(BaseModel):
    photo_filename: str
    face_box: Box
    face_shape: str
    hair_type: str
    landmarks: List[Point]
    hair_roi: Box
    debug: Dict[str, float]
    hair_length: str
    hair_type_conf: Optional[float] = None
    hair_length_conf: Optional[float] = None

class StyleSuggestion(BaseModel):
    style_id: str
    name: str
    why: str

class SuggestRequest(BaseModel):
    face_shape: str
    hair_type: str
    hair_length: Optional[str] = None  # <- optional supaya backend & UI fleksibel

class SuggestResponse(BaseModel):
    suggestions: List[StyleSuggestion]
