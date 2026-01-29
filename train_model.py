#!/usr/bin/env python3
"""
Training Module for Pickup Demand Heatmap System
=================================================
Trains, evaluates, and saves demand prediction models.

Supports:
- Training new models from scratch
- Loading existing saved models
- Multiple model types (Random Forest, Gradient Boosting, XGBoost, LightGBM)
- Both temporal-only and zone-based prediction

Usage:
    # Train new model
    python train_model.py --input features.csv --output models/model.pkl --train

    # Load existing model
    python train_model.py --input features.csv --load-model models/model.pkl --predict
"""

import argparse
import logging
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple, Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)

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

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DemandPredictor:
    """
    ML model for predicting pickup demand.
    
    Supports:
    - Multiple model architectures
    - Temporal-only and spatiotemporal prediction
    - Model persistence (save/load)
    - Comprehensive evaluation metrics
    """
    
    # Feature columns for temporal-only prediction
    TEMPORAL_FEATURES = [
        'hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'
    ]
    
    # Additional features if available
    OPTIONAL_FEATURES = ['week_of_year', 'year', 'month_sin', 'month_cos']
    
    def __init__(
        self,
        model_type: str = 'random_forest',
        random_state: int = 42,
        include_zone: bool = True
    ):
        """
        Initialize predictor.
        
        Args:
            model_type: One of 'random_forest', 'gradient_boosting', 
                       'xgboost', 'lightgbm', 'ridge'
            random_state: Random seed for reproducibility
            include_zone: Whether to include zone_id as feature
        """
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
        """Initialize the underlying ML model."""
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=self.random_state
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=self.random_state
            )
        elif self.model_type == 'xgboost':
            if not HAS_XGBOOST:
                raise ImportError(
                    "XGBoost not installed. Install with: pip install xgboost"
                )
            self.model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                n_jobs=-1,
                random_state=self.random_state,
                verbosity=0
            )
        elif self.model_type == 'lightgbm':
            if not HAS_LIGHTGBM:
                raise ImportError(
                    "LightGBM not installed. Install with: pip install lightgbm"
                )
            self.model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                n_jobs=-1,
                random_state=self.random_state,
                verbose=-1
            )
        elif self.model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}. "
                           f"Choose from: random_forest, gradient_boosting, "
                           f"xgboost, lightgbm, ridge")
        
        logger.info(f"Initialized {self.model_type} model")
    
    def prepare_features(
        self,
        df: pd.DataFrame,
        fit_encoders: bool = True
    ) -> np.ndarray:
        """
        Prepare feature matrix from DataFrame.
        
        Args:
            df: Input DataFrame with features
            fit_encoders: Whether to fit encoders (True for training)
            
        Returns:
            Feature matrix as numpy array
        """
        feature_cols = []
        df = df.copy()
        
        # Add temporal features
        for col in self.TEMPORAL_FEATURES:
            if col in df.columns:
                feature_cols.append(col)
        
        # Add optional features if available
        for col in self.OPTIONAL_FEATURES:
            if col in df.columns:
                feature_cols.append(col)
        
        # Handle zone_id if requested
        if self.include_zone and 'zone_id' in df.columns:
            if fit_encoders:
                self.zone_encoder = LabelEncoder()
                df['zone_encoded'] = self.zone_encoder.fit_transform(
                    df['zone_id'].fillna(-1).astype(int)
                )
            else:
                if self.zone_encoder is None:
                    raise ValueError("Zone encoder not fitted. Train model first.")
                # Handle unseen zones
                known_zones = set(self.zone_encoder.classes_)
                df['zone_encoded'] = df['zone_id'].fillna(-1).astype(int).apply(
                    lambda x: self.zone_encoder.transform([x])[0] 
                    if x in known_zones else -1
                )
            feature_cols.append('zone_encoded')
        
        self.feature_columns = feature_cols
        X = df[feature_cols].values.astype(float)
        
        # Handle any remaining NaN
        X = np.nan_to_num(X, nan=0.0)
        
        return X
    
    def train(
        self,
        df: pd.DataFrame,
        target_col: str = 'pickup_count',
        test_size: float = 0.2,
        use_time_split: bool = True
    ) -> Dict:
        """
        Train the demand prediction model.
        
        Args:
            df: DataFrame with features and target
            target_col: Name of target column (pickup count)
            test_size: Fraction of data for testing (0.2 = 20%)
            use_time_split: Use chronological split (recommended for time series)
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Training {self.model_type} model on {len(df):,} samples")
        
        # Sort by time for proper temporal split
        if 'time_bin' in df.columns:
            df = df.sort_values('time_bin').reset_index(drop=True)
        
        # Prepare features and target
        X = self.prepare_features(df, fit_encoders=True)
        y = df[target_col].values
        
        logger.info(f"Features ({len(self.feature_columns)}): {self.feature_columns}")
        logger.info(f"Target: {target_col} (mean={y.mean():.2f}, std={y.std():.2f})")
        
        # Split data
        if use_time_split:
            # Chronological split: first 80% for training, last 20% for testing
            split_idx = int(len(df) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            logger.info(f"Using chronological split at index {split_idx}")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state
            )
        
        logger.info(f"Train: {len(X_train):,} samples, Test: {len(X_test):,} samples")
        
        # Scale features for linear models
        if self.model_type == 'ridge':
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
        
        # Train model
        logger.info("Training model...")
        self.model.fit(X_train, y_train)
        logger.info("Training complete!")
        
        # Generate predictions
        y_pred_train = np.maximum(self.model.predict(X_train), 0)
        y_pred_test = np.maximum(self.model.predict(X_test), 0)
        
        # Calculate metrics
        metrics = {
            'train': self._calculate_metrics(y_train, y_pred_train),
            'test': self._calculate_metrics(y_test, y_pred_test)
        }
        
        # Feature importance (tree-based models)
        if hasattr(self.model, 'feature_importances_'):
            importance = dict(zip(
                self.feature_columns,
                self.model.feature_importances_
            ))
            metrics['feature_importance'] = dict(
                sorted(importance.items(), key=lambda x: x[1], reverse=True)
            )
        
        # Store metadata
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
        
        # Print results
        self._print_metrics(metrics)
        
        return metrics
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate regression metrics."""
        metrics = {
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'r2': float(r2_score(y_true, y_pred)),
            'mean_actual': float(np.mean(y_true)),
            'mean_predicted': float(np.mean(y_pred))
        }
        
        # MAPE (only where y_true > 0 to avoid division by zero)
        mask = y_true > 0
        if mask.sum() > 0:
            metrics['mape'] = float(np.mean(
                np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]
            ))
        
        return metrics
    
    def _print_metrics(self, metrics: Dict):
        """Print training metrics in a nice format."""
        print("\n" + "="*65)
        print("MODEL TRAINING RESULTS")
        print("="*65)
        print(f"Model Type: {self.model_type}")
        print(f"Features: {len(self.feature_columns)}")
        
        for split_name in ['train', 'test']:
            if split_name in metrics:
                m = metrics[split_name]
                print(f"\n{split_name.upper()} SET:")
                print(f"  MAE:  {m['mae']:.3f} pickups")
                print(f"  RMSE: {m['rmse']:.3f} pickups")
                print(f"  R²:   {m['r2']:.4f}")
                if 'mape' in m:
                    print(f"  MAPE: {m['mape']*100:.2f}%")
                print(f"  Mean Actual:    {m['mean_actual']:.2f}")
                print(f"  Mean Predicted: {m['mean_predicted']:.2f}")
        
        if 'feature_importance' in metrics:
            print("\nTOP 10 FEATURE IMPORTANCE:")
            for i, (feat, imp) in enumerate(
                list(metrics['feature_importance'].items())[:10]
            ):
                bar = "█" * int(imp * 50)
                print(f"  {i+1:2}. {feat:20} {imp:.4f} {bar}")
        
        print("="*65)
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for new data.
        
        Args:
            df: DataFrame with features (same columns as training)
            
        Returns:
            Array of predicted demand values
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")
        
        X = self.prepare_features(df, fit_encoders=False)
        
        if self.model_type == 'ridge':
            X = self.scaler.transform(X)
        
        predictions = self.model.predict(X)
        
        # Clip negative values (demand can't be negative)
        return np.maximum(predictions, 0)
    
    def save(self, filepath: str):
        """
        Save model to disk.
        
        Args:
            filepath: Path to save model (e.g., 'models/model.pkl')
        """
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
        
        # Save metadata as readable JSON
        metadata_path = filepath.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
        
        logger.info(f"Saved model to {filepath}")
        logger.info(f"Saved metadata to {metadata_path}")
    
    @classmethod
    def load(cls, filepath: str) -> 'DemandPredictor':
        """
        Load model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded DemandPredictor instance
        """
        logger.info(f"Loading model from {filepath}")
        
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        # Create instance with saved parameters
        predictor = cls(
            model_type=save_data['model_type'],
            include_zone=save_data.get('include_zone', True)
        )
        
        # Restore saved state
        predictor.model = save_data['model']
        predictor.scaler = save_data['scaler']
        predictor.zone_encoder = save_data['zone_encoder']
        predictor.feature_columns = save_data['feature_columns']
        predictor.metadata = save_data.get('metadata', {})
        
        logger.info(f"Loaded {predictor.model_type} model with "
                   f"{len(predictor.feature_columns)} features")
        
        return predictor
    
    def get_info(self) -> str:
        """Get model information as formatted string."""
        info = [
            f"Model Type: {self.model_type}",
            f"Features: {self.feature_columns}",
            f"Include Zone: {self.include_zone}",
        ]
        if self.metadata:
            info.append(f"Trained At: {self.metadata.get('trained_at', 'N/A')}")
            if 'metrics' in self.metadata and 'test' in self.metadata['metrics']:
                test_r2 = self.metadata['metrics']['test'].get('r2', 'N/A')
                info.append(f"Test R²: {test_r2}")
        return "\n".join(info)


def main():
    """CLI entry point for model training."""
    parser = argparse.ArgumentParser(
        description='Train or load pickup demand prediction model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train a new Random Forest model
    python train_model.py --input features.csv --output models/rf_model.pkl --train

    # Train with XGBoost
    python train_model.py --input features.csv --output models/xgb_model.pkl --train --model xgboost

    # Load existing model and evaluate
    python train_model.py --input features.csv --load-model models/rf_model.pkl

    # RETRAIN existing model with NEW data (combines learning)
    python train_model.py --input new_features.csv --load-model models/old_model.pkl --retrain --output models/updated_model.pkl

    # Train without zone features (temporal-only)
    python train_model.py --input features.csv --output models/temporal_model.pkl --train --no-zone
        """
    )
    
    # Input/Output
    parser.add_argument('--input', '-i', required=True,
                        help='Input features CSV file')
    parser.add_argument('--output', '-o', default='models/demand_model.pkl',
                        help='Output model path (default: models/demand_model.pkl)')
    
    # Training mode
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--train', action='store_true',
                            help='Train a new model from scratch')
    mode_group.add_argument('--load-model', metavar='PATH',
                            help='Load existing model from PATH (for evaluation or retraining)')
    
    # Retrain option (use with --load-model)
    parser.add_argument('--retrain', action='store_true',
                        help='Retrain loaded model with new data (use with --load-model)')
    
    # Model options
    parser.add_argument('--model', '-m', 
                        choices=['random_forest', 'gradient_boosting', 
                                 'xgboost', 'lightgbm', 'ridge'],
                        default='random_forest',
                        help='Model type (default: random_forest)')
    parser.add_argument('--no-zone', action='store_true',
                        help='Exclude zone_id from features (temporal-only model)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set fraction (default: 0.2)')
    parser.add_argument('--random-split', action='store_true',
                        help='Use random split instead of chronological')
    
    # Data combination options
    parser.add_argument('--combine-data', metavar='PATH',
                        help='Combine input data with this existing CSV before training')
    
    # Other options
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Load data
        logger.info(f"Loading data from {args.input}")
        df = pd.read_csv(args.input, parse_dates=['time_bin'])
        logger.info(f"Loaded {len(df):,} records from input")
        
        # Combine with existing data if specified
        if args.combine_data:
            logger.info(f"Combining with existing data from {args.combine_data}")
            existing_df = pd.read_csv(args.combine_data, parse_dates=['time_bin'])
            logger.info(f"Existing data: {len(existing_df):,} records")
            
            # Concatenate and remove duplicates
            df = pd.concat([existing_df, df], ignore_index=True)
            df = df.drop_duplicates(subset=['time_bin', 'zone_id'] if 'zone_id' in df.columns else ['time_bin'])
            df = df.sort_values('time_bin').reset_index(drop=True)
            logger.info(f"Combined data: {len(df):,} records (after deduplication)")
        
        if args.train:
            # ===== TRAIN NEW MODEL FROM SCRATCH =====
            print("\n" + "="*65)
            print("MODE: Training NEW model from scratch")
            print("="*65)
            
            predictor = DemandPredictor(
                model_type=args.model,
                include_zone=not args.no_zone
            )
            
            metrics = predictor.train(
                df,
                target_col='pickup_count',
                test_size=args.test_size,
                use_time_split=not args.random_split
            )
            
            # Save model
            predictor.save(args.output)
            
            print(f"\n✅ NEW model saved to: {args.output}")
            
        elif args.load_model and args.retrain:
            # ===== RETRAIN EXISTING MODEL WITH NEW DATA =====
            print("\n" + "="*65)
            print("MODE: Retraining existing model with new/additional data")
            print("="*65)
            
            # Load existing model to get its configuration
            old_predictor = DemandPredictor.load(args.load_model)
            
            print(f"\nLoaded existing model:")
            print(f"  Type: {old_predictor.model_type}")
            print(f"  Features: {old_predictor.feature_columns}")
            print(f"  Original training samples: {old_predictor.metadata.get('train_samples', 'N/A')}")
            
            # Create new predictor with same configuration
            predictor = DemandPredictor(
                model_type=old_predictor.model_type,
                include_zone=old_predictor.include_zone
            )
            
            print(f"\nRetraining on {len(df):,} records...")
            
            # Train on new/combined data
            metrics = predictor.train(
                df,
                target_col='pickup_count',
                test_size=args.test_size,
                use_time_split=not args.random_split
            )
            
            # Save updated model
            predictor.save(args.output)
            
            print(f"\n✅ RETRAINED model saved to: {args.output}")
            print(f"   (Old model at {args.load_model} is unchanged)")
            
        elif args.load_model:
            # ===== LOAD MODEL FOR EVALUATION ONLY =====
            print("\n" + "="*65)
            print("MODE: Loading model for evaluation (no training)")
            print("="*65)
            
            predictor = DemandPredictor.load(args.load_model)
            
            print("\nLOADED MODEL INFO:")
            print(predictor.get_info())
            print("="*65)
            
            # Evaluate on the data
            if 'pickup_count' in df.columns:
                predictions = predictor.predict(df)
                actual = df['pickup_count'].values
                
                metrics = predictor._calculate_metrics(actual, predictions)
                
                print("\nEVALUATION ON PROVIDED DATA:")
                print(f"  Records evaluated: {len(df):,}")
                print(f"  MAE:  {metrics['mae']:.3f} pickups")
                print(f"  RMSE: {metrics['rmse']:.3f} pickups")
                print(f"  R²:   {metrics['r2']:.4f}")
                if 'mape' in metrics:
                    print(f"  MAPE: {metrics['mape']*100:.2f}%")
                print("="*65)
                
                print("\n💡 TIP: To retrain this model with new data, use:")
                print(f"   python train_model.py --input NEW_DATA.csv --load-model {args.load_model} --retrain --output models/updated_model.pkl")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
