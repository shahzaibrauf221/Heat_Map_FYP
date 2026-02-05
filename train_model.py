#!/usr/bin/env python3
"""
Training Module for Pickup Demand Prediction
=============================================
Trains, evaluates, and saves demand prediction models.

Usage:
    python train_model.py --input data/features.csv --output models/model.pkl --train
    python train_model.py --input data/features.csv --load-model models/model.pkl
"""

import argparse
import logging
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Optional: XGBoost/LightGBM
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DemandPredictor:
    """ML model for predicting pickup demand."""

    TEMPORAL_FEATURES = [
        'hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'
    ]

    OPTIONAL_FEATURES = ['week_of_year', 'year', 'month_sin', 'month_cos']

    def __init__(
        self,
        model_type: str = 'random_forest',
        random_state: int = 42,
        include_zone: bool = True
    ):
        self.model_type = model_type
        self.random_state = random_state
        self.include_zone = include_zone

        self.model = None
        self.scaler = StandardScaler()
        self.zone_encoder: Optional[LabelEncoder] = None
        self.feature_columns: List[str] = []
        self.metadata: Dict[str, Any] = {}

        self._init_model()

    def _init_model(self):
        """Initialize the ML model based on model_type."""
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100, max_depth=12, min_samples_split=10,
                min_samples_leaf=5, n_jobs=-1, random_state=self.random_state
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                random_state=self.random_state
            )
        elif self.model_type == 'xgboost':
            if not HAS_XGBOOST:
                raise ImportError("XGBoost not installed. Install with: pip install xgboost")
            self.model = xgb.XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                n_jobs=-1, random_state=self.random_state, verbosity=0
            )
        elif self.model_type == 'lightgbm':
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
            self.model = lgb.LGBMRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                n_jobs=-1, random_state=self.random_state, verbose=-1
            )
        elif self.model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        logger.info(f"Initialized {self.model_type} model")

    @staticmethod
    def _clean_zone_series(zone_series: pd.Series) -> pd.Series:
        """Make zone_id safe for encoding."""
        return zone_series.astype("string").fillna("UNKNOWN").str.strip()

    def prepare_features(self, df: pd.DataFrame, fit_encoders: bool = True) -> np.ndarray:
        """Prepare feature matrix from DataFrame."""
        feature_cols: List[str] = []
        df = df.copy()

        # Temporal features
        for col in self.TEMPORAL_FEATURES:
            if col in df.columns:
                feature_cols.append(col)

        # Optional features
        for col in self.OPTIONAL_FEATURES:
            if col in df.columns:
                feature_cols.append(col)

        # Zone feature (supports string zones like NR1)
        if self.include_zone and 'zone_id' in df.columns:
            z = self._clean_zone_series(df['zone_id'])

            if fit_encoders:
                self.zone_encoder = LabelEncoder()
                df['zone_encoded'] = self.zone_encoder.fit_transform(z)
            else:
                if self.zone_encoder is None:
                    raise ValueError("Zone encoder not fitted. Train or load model first.")

                # Handle unseen zones safely -> -1
                known = set(self.zone_encoder.classes_)
                df['zone_encoded'] = z.apply(
                    lambda x: int(self.zone_encoder.transform([x])[0]) if x in known else -1
                )

            feature_cols.append('zone_encoded')

        self.feature_columns = feature_cols

        X = df[feature_cols].values.astype(float)
        X = np.nan_to_num(X, nan=0.0)
        return X

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = 'pickup_count',
        test_size: float = 0.2,
        use_time_split: bool = True
    ) -> Dict:
        """Train the model on provided data."""
        logger.info(f"Training {self.model_type} on {len(df):,} samples")

        if 'time_bin' in df.columns:
            df = df.sort_values('time_bin').reset_index(drop=True)

        X = self.prepare_features(df, fit_encoders=True)
        y = df[target_col].values

        logger.info(f"Features ({len(self.feature_columns)}): {self.feature_columns}")

        if use_time_split:
            split_idx = int(len(df) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state
            )

        logger.info(f"Train: {len(X_train):,}, Test: {len(X_test):,}")

        if self.model_type == 'ridge':
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)

        logger.info("Training model...")
        self.model.fit(X_train, y_train)
        logger.info("Training complete!")

        y_pred_train = np.maximum(self.model.predict(X_train), 0)
        y_pred_test = np.maximum(self.model.predict(X_test), 0)

        metrics = {
            'train': self._calculate_metrics(y_train, y_pred_train),
            'test': self._calculate_metrics(y_test, y_pred_test)
        }

        if hasattr(self.model, 'feature_importances_'):
            importance = dict(zip(self.feature_columns, self.model.feature_importances_))
            metrics['feature_importance'] = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

        self.metadata = {
            'model_type': self.model_type,
            'feature_columns': self.feature_columns,
            'include_zone': self.include_zone,
            'target_col': target_col,
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'trained_at': datetime.now().isoformat(),
            'metrics': metrics
        }

        self._print_metrics(metrics)
        return metrics

    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'r2': float(r2_score(y_true, y_pred)),
            'mean_actual': float(np.mean(y_true)),
            'mean_predicted': float(np.mean(y_pred))
        }

    def _print_metrics(self, metrics: Dict):
        """Print training metrics summary."""
        print("\n" + "=" * 65)
        print("MODEL TRAINING RESULTS")
        print("=" * 65)
        print(f"Model Type: {self.model_type}")
        print(f"Features: {len(self.feature_columns)}")

        for split_name in ['train', 'test']:
            if split_name in metrics:
                m = metrics[split_name]
                print(f"\n{split_name.upper()} SET:")
                print(f"  MAE:  {m['mae']:.3f} pickups")
                print(f"  RMSE: {m['rmse']:.3f} pickups")
                print(f"  R²:   {m['r2']:.4f}")

        if 'feature_importance' in metrics:
            print("\nTOP 10 FEATURE IMPORTANCE:")
            for i, (feat, imp) in enumerate(list(metrics['feature_importance'].items())[:10]):
                bar = "█" * int(imp * 50)
                print(f"  {i + 1:2}. {feat:20} {imp:.4f} {bar}")

        print("=" * 65)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate predictions for input DataFrame."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")

        X = self.prepare_features(df, fit_encoders=False)

        if self.model_type == 'ridge':
            X = self.scaler.transform(X)

        predictions = self.model.predict(X)
        return np.maximum(predictions, 0)

    def save(self, filepath: str):
        """Save model to file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            'model': self.model,
            'scaler': self.scaler,
            'zone_encoder': self.zone_encoder,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type,
            'include_zone': self.include_zone,
            'metadata': self.metadata
        }

        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)

        # Also save metadata as JSON
        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)

        logger.info(f"Saved model to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'DemandPredictor':
        """Load model from file."""
        logger.info(f"Loading model from {filepath}")

        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)

        predictor = cls(
            model_type=save_data['model_type'],
            include_zone=save_data.get('include_zone', True)
        )

        predictor.model = save_data['model']
        predictor.scaler = save_data['scaler']
        predictor.zone_encoder = save_data['zone_encoder']
        predictor.feature_columns = save_data['feature_columns']
        predictor.metadata = save_data.get('metadata', {})

        logger.info(f"Loaded {predictor.model_type} model with {len(predictor.feature_columns)} features")
        
        if predictor.zone_encoder is not None:
            logger.info(f"Model supports {len(predictor.zone_encoder.classes_)} zones")
        
        return predictor

    def get_zones(self) -> List[str]:
        """Get list of zones the model was trained on."""
        if self.zone_encoder is not None:
            return list(self.zone_encoder.classes_)
        return []


def main():
    parser = argparse.ArgumentParser(description='Train or load demand prediction model')
    parser.add_argument('--input', '-i', required=True, help='Input features CSV')
    parser.add_argument('--output', '-o', default='models/model.pkl', help='Output model path')

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--train', action='store_true', help='Train new model')
    mode_group.add_argument('--load-model', metavar='PATH', help='Load existing model')

    parser.add_argument('--retrain', action='store_true', help='Retrain loaded model')
    parser.add_argument('--model', '-m', choices=['random_forest', 'gradient_boosting', 'xgboost', 'lightgbm', 'ridge'],
                        default='random_forest', help='Model type')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set fraction')

    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input, parse_dates=['time_bin'])
        logger.info(f"Loaded {len(df):,} records")

        if args.train:
            predictor = DemandPredictor(model_type=args.model)
            predictor.train(df, test_size=args.test_size)
            predictor.save(args.output)
            print(f"\n✅ Model saved to: {args.output}")

        elif args.load_model and args.retrain:
            old_predictor = DemandPredictor.load(args.load_model)
            predictor = DemandPredictor(model_type=old_predictor.model_type)
            predictor.train(df, test_size=args.test_size)
            predictor.save(args.output)
            print(f"\n✅ Retrained model saved to: {args.output}")

        elif args.load_model:
            predictor = DemandPredictor.load(args.load_model)
            if 'pickup_count' in df.columns:
                predictions = predictor.predict(df)
                actual = df['pickup_count'].values
                metrics = predictor._calculate_metrics(actual, predictions)
                print(f"\nEvaluation on provided data:")
                print(f"  MAE: {metrics['mae']:.3f}, RMSE: {metrics['rmse']:.3f}, R²: {metrics['r2']:.4f}")

    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
