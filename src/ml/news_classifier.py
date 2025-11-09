"""
News impact classification using NLP.

TF-IDF + Logistic Regression for classifying news impact as high/medium/low.
Falls back to keyword rules if disabled or low confidence.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.utils.logger import get_logger

logger = get_logger(__name__)


class NewsClassifier:
    """News impact classifier using NLP."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize news classifier.
        
        Args:
            config: News configuration
        """
        self.config = config
        self.news_config = config.get("news", {})
        self.classifier_config = self.news_config.get("classifier", {})
        self.enabled = self.classifier_config.get("enabled", False)
        self.min_confidence = self.classifier_config.get("min_confidence", 0.65)
        self.model_path = self.classifier_config.get("model_path", "models/news_classifier.pkl")
        
        # Model components
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.model: Optional[LogisticRegression] = None
        
        # Fallback keywords
        self.high_impact_keywords = self.news_config.get("high_impact_keywords", [])
        
        logger.info(f"News classifier initialized: enabled={self.enabled}")
    
    def train(
        self,
        titles: list[str],
        descriptions: list[str],
        labels: list[int],  # 0=low, 1=medium, 2=high
    ) -> None:
        """
        Train news classifier.
        
        Args:
            titles: News titles
            descriptions: News descriptions
            labels: Impact labels (0=low, 1=medium, 2=high)
        """
        if not self.enabled:
            logger.warning("Classifier disabled, skipping training")
            return
        
        # Combine title and description
        texts = [f"{title} {desc}" for title, desc in zip(titles, descriptions)]
        
        # TF-IDF vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        X = self.vectorizer.fit_transform(texts)
        
        # Train classifier
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.model.fit(X, labels)
        
        logger.info(f"News classifier trained on {len(texts)} samples")
    
    def predict_impact(
        self,
        title: str,
        description: str,
    ) -> tuple[str, float]:
        """
        Predict news impact.
        
        Args:
            title: News title
            description: News description
            
        Returns:
            Tuple of (impact_level, confidence)
            impact_level: "high", "medium", or "low"
            confidence: Prediction confidence [0, 1]
        """
        # Fallback to keyword rules if disabled
        if not self.enabled or self.model is None or self.vectorizer is None:
            return self._keyword_fallback(title, description)
        
        # Combine text
        text = f"{title} {description}"
        
        # Vectorize
        X = self.vectorizer.transform([text])
        
        # Predict
        proba = self.model.predict_proba(X)[0]
        predicted_class = self.model.predict(X)[0]
        confidence = float(max(proba))
        
        # Map class to label
        impact_map = {0: "low", 1: "medium", 2: "high"}
        impact_level = impact_map.get(predicted_class, "low")
        
        # Check confidence threshold
        if confidence < self.min_confidence:
            logger.debug(f"Low confidence ({confidence:.2f}), falling back to keywords")
            return self._keyword_fallback(title, description)
        
        return impact_level, confidence
    
    def _keyword_fallback(self, title: str, description: str) -> tuple[str, float]:
        """
        Fallback to keyword-based classification.
        
        Args:
            title: News title
            description: News description
            
        Returns:
            Tuple of (impact_level, confidence)
        """
        text = f"{title} {description}".lower()
        
        # Check for high-impact keywords
        for keyword in self.high_impact_keywords:
            if keyword.lower() in text:
                return "high", 0.8  # High confidence for keyword match
        
        # Default to medium
        return "medium", 0.5
    
    def save_model(self, filepath: Optional[str] = None) -> None:
        """Save trained model to disk."""
        if not self.enabled or self.model is None:
            return
        
        import pickle
        from pathlib import Path
        
        filepath = filepath or self.model_path
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            "vectorizer": self.vectorizer,
            "model": self.model,
            "config": self.classifier_config,
        }
        
        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        
        logger.info(f"News classifier saved to {path}")
    
    def load_model(self, filepath: Optional[str] = None) -> None:
        """Load trained model from disk."""
        import pickle
        from pathlib import Path
        
        filepath = filepath or self.model_path
        path = Path(filepath)
        
        if not path.exists():
            logger.warning(f"Model file not found: {path}, using keyword fallback")
            return
        
        with open(path, "rb") as f:
            model_data = pickle.load(f)
        
        self.vectorizer = model_data.get("vectorizer")
        self.model = model_data.get("model")
        
        logger.info(f"News classifier loaded from {path}")
