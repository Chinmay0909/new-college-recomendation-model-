#!/usr/bin/env python3
"""
College Recommendation FastAPI Backend
This FastAPI application loads a pretrained PKL model and provides college recommendations.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os
from typing import Dict, List, Optional
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from simple_h5_model import SimplePKLModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models
class RecommendationRequest(BaseModel):
    branch: str = Field(..., description="Desired branch/stream")
    jee_rank: int = Field(..., gt=0, description="JEE Main rank")
    cet_rank: int = Field(..., gt=0, description="CET rank")
    reservation: str = Field("GOPENS", description="Reservation category (e.g., GOPENS, EWS, OBC, SC, ST)")
    top_n: int = Field(15, ge=1, le=50, description="Number of recommendations to return")

class StudentProfile(BaseModel):
    branch: str
    jee_rank: int
    cet_rank: int
    reservation: str
    jee_percentile: float
    cet_percentile: float
    used_percentile: float
    used_rank: int

class CollegeRecommendation(BaseModel):
    college: str
    score: float
    base_score: float

class RecommendationResponse(BaseModel):
    success: bool
    student_profile: StudentProfile
    recommendations: List[CollegeRecommendation]
    total_colleges_analyzed: int
    model_info: Dict

class ErrorResponse(BaseModel):
    success: bool
    error: str
    available_branches: Optional[List[str]] = None

class ModelInfo(BaseModel):
    is_loaded: bool
    model_path: str
    total_branches: int
    total_colleges: int
    total_reservations: int
    feature_importances: List[float]

# Global variable for the API instance
api_instance = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global api_instance
    api_instance = CollegeRecommendationAPI()
    if not api_instance.is_loaded:
        logger.error("Failed to load model during startup")
    yield
    logger.info("Shutting down the application")

app = FastAPI(
    title="College Recommendation API",
    description="FastAPI backend for college recommendations based on student profiles",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

class CollegeRecommendationAPI:
    """
    College Recommendation API class that uses SimplePKLModel
    to provide college recommendations based on student inputs.
    """

    def __init__(self, model_path: str = 'college_model.pkl'):
        """
        Initialize the API with model path

        Args:
            model_path (str): Path to the pretrained PKL model file
        """
        self.model_path = model_path
        self.model = SimplePKLModel()
        self.is_loaded = False

        # Load the model on initialization
        self.load_model()
    
    def load_model(self) -> bool:
        """
        Load the pretrained PKL model

        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            if os.path.exists(self.model_path):
                # Load existing model
                if self.model.load_pkl_model(self.model_path):
                    self.is_loaded = True
                    logger.info(f"Model loaded successfully from {self.model_path}")
                    return True
                else:
                    logger.warning(f"Failed to load model from {self.model_path}")
                    # Try to train a new model
                    return self.train_and_save_model()
            else:
                logger.warning(f"Model file not found: {self.model_path}")
                # Train a new model
                return self.train_and_save_model()

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False

    def train_and_save_model(self) -> bool:
        """
        Train a new model and save it

        Returns:
            bool: True if model trained and saved successfully
        """
        try:
            logger.info("Training new model...")
            if self.model.train_model():
                self.model.save_pkl_model(self.model_path)
                self.is_loaded = True
                logger.info(f"New model trained and saved to {self.model_path}")
                return True
            else:
                logger.error("Failed to train model")
                return False
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False
    
    def get_recommendations(self, branch: str, jee_rank: int, cet_rank: int,
                          reservation: str = 'GOPENS', top_n: int = 15) -> Dict:
        """
        Get college recommendations for a student

        Args:
            branch (str): Desired branch
            jee_rank (int): JEE Main rank
            cet_rank (int): CET rank
            reservation (str): Reservation category
            top_n (int): Number of top recommendations to return

        Returns:
            Dict: Dictionary containing recommendations and metadata
        """
        if not self.is_loaded:
            return {
                'success': False,
                'error': 'Model not loaded',
                'recommendations': []
            }

        try:
            # Get recommendations from the model
            recommendations = self.model.predict_colleges(
                branch=branch,
                jee_rank=jee_rank,
                cet_rank=cet_rank,
                reservation=reservation,
                top_n=top_n
            )

            if not recommendations:
                # Try to find similar branches
                all_branches = self.model.get_available_branches()
                similar_branches = [b for b in all_branches if any(word in b.lower() for word in branch.lower().split())]

                return {
                    'success': False,
                    'error': f'Branch "{branch}" not found or no recommendations available',
                    'available_branches': similar_branches[:10] if similar_branches else list(all_branches)[:10],
                    'recommendations': []
                }

            # Convert ranks to percentiles
            jee_percentile = self.model.rank_to_percentile(jee_rank)
            cet_percentile = self.model.rank_to_percentile(cet_rank)
            student_percentile = max(jee_percentile, cet_percentile)
            student_rank = min(jee_rank, cet_rank)

            # Format recommendations
            formatted_recommendations = [
                {
                    'college': college,
                    'score': score,
                    'base_score': score  # Using same score for both
                }
                for college, score in recommendations
            ]

            # Prepare response
            response = {
                'success': True,
                'student_profile': {
                    'branch': branch,
                    'jee_rank': jee_rank,
                    'cet_rank': cet_rank,
                    'reservation': reservation,
                    'jee_percentile': round(jee_percentile, 2),
                    'cet_percentile': round(cet_percentile, 2),
                    'used_percentile': round(student_percentile, 2),
                    'used_rank': student_rank
                },
                'recommendations': formatted_recommendations,
                'total_colleges_analyzed': len(self.model.college_encoder.classes_),
                'model_info': {
                    'model_path': self.model_path,
                    'feature_importances': self.model.model.feature_importances_.tolist() if self.model.model else [],
                    'model_type': 'RandomForest with Reservation'
                }
            }

            logger.info(f"Generated {len(formatted_recommendations)} recommendations for {branch} with {reservation} reservation")
            return response

        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            return {
                'success': False,
                'error': str(e),
                'recommendations': []
            }
    
    def get_available_branches(self) -> List[str]:
        """
        Get list of available branches

        Returns:
            List[str]: List of available branches
        """
        if not self.is_loaded:
            return []
        return self.model.get_available_branches()

    def get_available_colleges(self) -> List[str]:
        """
        Get list of available colleges

        Returns:
            List[str]: List of available colleges
        """
        if not self.is_loaded:
            return []
        return sorted(self.model.college_encoder.classes_.tolist())

    def get_available_reservations(self) -> List[str]:
        """
        Get list of available reservation categories

        Returns:
            List[str]: List of available reservation categories
        """
        if not self.is_loaded:
            return []
        return self.model.get_available_reservations()

    def get_model_info(self) -> Dict:
        """
        Get model information

        Returns:
            Dict: Model information
        """
        return {
            'is_loaded': self.is_loaded,
            'model_path': self.model_path,
            'total_branches': len(self.model.branch_encoder.classes_) if self.is_loaded else 0,
            'total_colleges': len(self.model.college_encoder.classes_) if self.is_loaded else 0,
            'total_reservations': len(self.model.reservation_encoder.classes_) if self.is_loaded else 0,
            'feature_importances': self.model.model.feature_importances_.tolist() if self.is_loaded and self.model.model else []
        }

# FastAPI Endpoints

@app.get("/", summary="Health Check")
async def health_check():
    """Health check endpoint"""
    return {"message": "College Recommendation API is running", "status": "healthy"}

@app.post("/recommendations", response_model=RecommendationResponse, summary="Get College Recommendations")
async def get_recommendations(request: RecommendationRequest):
    """
    Get college recommendations based on student profile

    - **branch**: Desired branch/stream (e.g., "Computer Science and Engineering")
    - **jee_rank**: JEE Main rank (must be > 0)
    - **cet_rank**: CET rank (must be > 0)
    - **reservation**: Reservation category (e.g., "GOPENS", "EWS", "OBC", "SC", "ST")
    - **top_n**: Number of recommendations to return (1-50, default: 15)
    """
    if not api_instance or not api_instance.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server status.")

    result = api_instance.get_recommendations(
        branch=request.branch,
        jee_rank=request.jee_rank,
        cet_rank=request.cet_rank,
        reservation=request.reservation,
        top_n=request.top_n
    )

    if not result['success']:
        if 'available_branches' in result:
            raise HTTPException(
                status_code=400,
                detail=result['error'],
                headers={"available_branches": str(result['available_branches'])}
            )
        else:
            raise HTTPException(status_code=500, detail=result['error'])

    return result

@app.get("/branches", response_model=List[str], summary="Get Available Branches")
async def get_available_branches():
    """Get list of all available branches/streams"""
    if not api_instance or not api_instance.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server status.")
    
    return api_instance.get_available_branches()

@app.get("/colleges", response_model=List[str], summary="Get Available Colleges")
async def get_available_colleges():
    """Get list of all available colleges"""
    if not api_instance or not api_instance.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server status.")

    return api_instance.get_available_colleges()

@app.get("/reservations", response_model=List[str], summary="Get Available Reservation Categories")
async def get_available_reservations():
    """Get list of all available reservation categories"""
    if not api_instance or not api_instance.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server status.")

    return api_instance.get_available_reservations()

@app.get("/model-info", response_model=ModelInfo, summary="Get Model Information")
async def get_model_info():
    """Get information about the loaded model"""
    if not api_instance:
        raise HTTPException(status_code=503, detail="API instance not initialized")

    return api_instance.get_model_info()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
