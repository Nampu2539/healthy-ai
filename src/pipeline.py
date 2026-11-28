"""Run the whole pipeline: python -m src.pipeline"""
from src.data.clean_data import clean_data
from src.features.feature_engineering import create_health_scores
from src.models.clustering import create_user_segments
from src.recommender.recommendation_engine import generate_recommendations

if __name__ == "__main__":
    clean_data()
    create_health_scores()
    create_user_segments()
    generate_recommendations()
