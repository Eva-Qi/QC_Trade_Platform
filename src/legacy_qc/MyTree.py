# MyTree.py - Phase 1 Fixed: Division protection and robust training threshold + Retraining Fix
from AlgorithmImports import *
import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class MyTree:
   # Centralized configuration - all parameters at top
   MIN_TRAINING_SAMPLES = 1000  # FIXED: Increased from 200 to match old tree
#    RETRAIN_THRESHOLD = 1000
   FORWARD_TICKS = 300
   CUMULATIVE_LIMIT = 1500
   
   # NEW: 基于预测次数的重训练配置
   RETRAIN_INTERVAL_PREDICTIONS = 2000  # 每1000次预测重训练一次
   
   # Feature engineering parameters
   WINDOW_SHORT = 50
   WINDOW_MED = 100
   WINDOW_LONG = 200
   
   # Model parameters
   LGBM_N_ESTIMATORS = 50
   LGBM_LEARNING_RATE = 0.1
   LGBM_MAX_DEPTH = 4
   LGBM_NUM_LEAVES = 15
   LGBM_MIN_CHILD_SAMPLES = 10

   # NEW: Forward Return调试配置
   FORWARD_DEBUG_INTERVAL = 1000  # 每1000次预测调试一次
   
   # Expected feature columns - fixed architecture
   FEATURE_COLUMNS = [
       'mid_price', 'spread_bps', 'order_imbalance', 'total_depth', 'price_change',
       'trade_intensity', 'buy_ratio', 'momentum_short', 'momentum_med',
       'volatility_short', 'volatility_med', 'bid_ask_ratio', 'depth_imbalance',
       'price_trend', 'volume_trend', 'price_lag1', 'imbalance_lag1'
   ]

   def __init__(self):
       self.model = None
       self.scaler = StandardScaler()
       self.logger = None
       self.is_trained = False
       self.cumulative_data = None
       self.last_training_size = 0
       self.prediction_count = 0
       self.training_count = 0
       
       # NEW: 添加重训练计数跟踪
       self.last_training_prediction_count = 0
       
       # Prediction distribution counters
       self.positive_predictions = 0
       self.negative_predictions = 0
       self.zero_predictions = 0
       
   def _log(self, message, level="INFO"):
       """Unified logging method"""
       if self.logger:
           prefix = "[TREE]" if level == "INFO" else f"[TREE-{level}]"
           self.logger(f"{prefix} {message}")
   
   def _validate_data(self, data, min_length=30):
       """Single data validation method"""
       return data is not None and len(data) >= min_length
   
   def _should_train(self, data_size):
       """FIXED: 修改为基于预测次数的重训练逻辑"""
       # 初始训练逻辑保持不变
       if not self.is_trained:
           return data_size >= self.MIN_TRAINING_SAMPLES
       
       # NEW: 基于预测次数的重训练（替换原有时间逻辑）
       predictions_since_training = self.prediction_count - self.last_training_prediction_count
       should_retrain = predictions_since_training >= self.RETRAIN_INTERVAL_PREDICTIONS
       
       if should_retrain:
           self._log(f"基于预测次数触发重训练: {predictions_since_training} >= {self.RETRAIN_INTERVAL_PREDICTIONS}")
       
       return should_retrain

   def _safe_pct_change(self, series, periods=1):
       """Safe percentage change calculation with infinity protection"""
       shifted = series.shift(periods)
       safe_denominator = shifted.replace(0, 1e-8)
       result = (series - shifted) / safe_denominator
       return result.replace([np.inf, -np.inf], 0.0)

   def debug_forward_returns_analysis(self, processed_data):
           """NEW: Forward return诊断 - 低频日志，验证预测窗口准确性"""
           
           if len(processed_data) < self.FORWARD_TICKS + 10:
               return
               
           try:
               # 计算tick时间间隔
               time_diffs = processed_data.index.to_series().diff().dropna()
               if len(time_diffs) == 0:
                   return
                   
               avg_tick_interval_seconds = time_diffs.mean().total_seconds()
               expected_forward_duration = avg_tick_interval_seconds * self.FORWARD_TICKS
               
               # 计算forward return的实际分布
               forward_returns = self._safe_pct_change(processed_data['mid_price'], self.FORWARD_TICKS).shift(-self.FORWARD_TICKS).dropna()
               
               if len(forward_returns) > 10:
                   self._log(f"[FORWARD-DEBUG-{self.prediction_count}] 平均tick间隔: {avg_tick_interval_seconds:.2f}秒")
                   self._log(f"[FORWARD-DEBUG-{self.prediction_count}] {self.FORWARD_TICKS}-tick预期时长: {expected_forward_duration:.1f}秒 ({expected_forward_duration/60:.1f}分钟)")
                   self._log(f"[FORWARD-DEBUG-{self.prediction_count}] Forward return分布: "
                           f"均值={forward_returns.mean():.8f}, "
                           f"标准差={forward_returns.std():.8f}, "
                           f"范围=[{forward_returns.min():.6f}, {forward_returns.max():.6f}]")
                   
                   # 检查与insight持续时间的匹配性
                   insight_duration_seconds = 150 * 60  # FIXED: 150分钟 = 9000秒
                   time_ratio = expected_forward_duration / insight_duration_seconds
                   self._log(f"[FORWARD-DEBUG-{self.prediction_count}] 预测窗口vs Insight持续时间: "
                           f"{expected_forward_duration:.0f}秒 / {insight_duration_seconds:.0f}秒 = {time_ratio:.3f}")
                   
                   if time_ratio > 0.8:
                       self._log(f"[FORWARD-WARNING] 预测窗口接近insight持续时间，可能需要调整", "WARN")
                   elif time_ratio < 0.1:
                       self._log(f"[FORWARD-WARNING] 预测窗口过短相对于insight持续时间", "WARN")
                       
           except Exception as e:
               self._log(f"Forward return调试错误: {str(e)}", "ERROR")

   def _process_data_for_ml(self, raw_data):
       """SIMPLIFIED: Basic data processing with immediate infinity protection"""
       if not self._validate_data(raw_data):
           return pd.DataFrame()
           
       # self._log(f"处理 {len(raw_data)} 个数据点")
       
       df = raw_data.copy()
       
       # Basic feature engineering with immediate cleaning
       df['is_trade'] = (df['Quantity'] > 0).astype(int)
       df['mid_price'] = np.where(df['is_trade'], df['Price'], (df['BidPrice'] + df['AskPrice']) / 2)
       
       # SIMPLIFIED: Basic spread calculation with immediate cleanup
       spread_raw = (df['AskPrice'] - df['BidPrice']) / df['mid_price'].replace(0, 1e-8)
       df['spread_bps'] = (spread_raw * 10000).replace([np.inf, -np.inf], 0.0)
       
       # Order flow features with immediate cleanup
       total_size = df['BidSize'] + df['AskSize']
       df['order_imbalance'] = ((df['BidSize'] - df['AskSize']) / total_size.replace(0, 1e-8)).replace([np.inf, -np.inf], 0.0)
       df['total_depth'] = total_size
       
       # FIXED: Replace unsafe pct_change with safe version
       df['price_change'] = self._safe_pct_change(df['mid_price'])
       
       # Trading features with safe rolling calculations
       df['trade_intensity'] = df['is_trade'].rolling(window=20, min_periods=1).mean()
       df['buy_pressure'] = (df['Price'] >= df['mid_price']).astype(int)
       df['buy_ratio'] = df['buy_pressure'].rolling(window=20, min_periods=1).mean()
       
       # Final cleanup
       return df.replace([np.inf, -np.inf], 0.0).fillna(0.0)

   def _create_training_features(self, processed_data):
       """SIMPLIFIED: Feature engineering with immediate infinity protection"""
       if not self._validate_data(processed_data, self.WINDOW_LONG):
           return pd.DataFrame()
           
       # self._log(f"从 {len(processed_data)} 个处理点创建特征")
       
       df = processed_data
       
       # Create feature dataframe with basic features
       features = df[['mid_price', 'spread_bps', 'order_imbalance', 'total_depth', 
                     'price_change', 'trade_intensity', 'buy_ratio']].copy()
       
       # FIXED: Safe momentum calculations with immediate cleanup
       features['momentum_short'] = self._safe_pct_change(df['mid_price'], self.WINDOW_SHORT)
       features['momentum_med'] = self._safe_pct_change(df['mid_price'], self.WINDOW_MED)
       
       # FIXED: Safe volatility calculations with immediate cleanup
       price_change_clean = df['price_change'].replace([np.inf, -np.inf], 0.0).fillna(0.0)
       features['volatility_short'] = price_change_clean.rolling(window=self.WINDOW_SHORT, min_periods=1).std().fillna(0.0)
       features['volatility_med'] = price_change_clean.rolling(window=self.WINDOW_MED, min_periods=1).std().fillna(0.0)
       
       # SIMPLIFIED: Basic order book ratios with simple protection
       features['bid_ask_ratio'] = (df['BidSize'] / df['AskSize'].replace(0, 1e-8)).replace([np.inf, -np.inf], 1.0)
       features['depth_imbalance'] = ((df['BidSize'] - df['AskSize']) / (df['BidSize'] + df['AskSize']).replace(0, 1e-8)).replace([np.inf, -np.inf], 0.0)
       
       # SIMPLIFIED: Basic trend calculation with safety
       def safe_trend(x):
           if len(x) < 2:
               return 0
           first, last = x.iloc[0], x.iloc[-1]
           if not (np.isfinite(first) and np.isfinite(last)) or first == 0:
               return 0
           return 1 if last > first else -1 if last < first else 0
       
       features['price_trend'] = df['mid_price'].rolling(window=self.WINDOW_SHORT, min_periods=1).apply(safe_trend, raw=False)
       
       # FIXED: Safe volume trend using safe pct_change
       features['volume_trend'] = self._safe_pct_change(df['total_depth'])
       
       # Simple lag features (safe operations)
       features['price_lag1'] = df['mid_price'].shift(1)
       features['imbalance_lag1'] = df['order_imbalance'].shift(1)
       
       # Ensure all expected features exist
       for feature in self.FEATURE_COLUMNS:
           if feature not in features.columns:
               features[feature] = 0.0
       
       # Final cleanup
       result = features[self.FEATURE_COLUMNS].fillna(0.0).replace([np.inf, -np.inf], 0.0)
       
       return result

   def _create_labels(self, feature_bars):
       """SIMPLIFIED: Safe forward return calculation"""
       # FIXED: Use safe pct_change for labels with forward shift
       labels = self._safe_pct_change(feature_bars['mid_price'], self.FORWARD_TICKS).shift(-self.FORWARD_TICKS)
       
       valid_labels = labels.dropna()
       if len(valid_labels) > 0:
           self._log(f"标签: 数量={len(valid_labels)}, 均值={valid_labels.mean():.8f}, "
                    f"标准差={valid_labels.std():.8f}")
       
       return labels

   def predict(self, raw_data, algorithm_logger=None):
       """Streamlined prediction with consistent error handling"""
       self.logger = algorithm_logger
       
       if not self._validate_data(raw_data):
           return 0.0
       
       try:
           # Check training
           data_size = len(raw_data)
           if self._should_train(data_size):
               self.training_count += 1
               self._log(f"训练触发 #{self.training_count}")
               
               if not self._internal_train(raw_data):
                   self._log("训练失败", "WARN")
           
           # Validate model state
           if not self.is_trained or not self.model or not hasattr(self.scaler, 'scale_'):
               self._log("无可用训练模型")
               return 0.0
           
           # Generate prediction with recent data
           recent_data = raw_data.tail(200) if len(raw_data) > 200 else raw_data
           processed_data = self._process_data_for_ml(recent_data)
           
           if not self._validate_data(processed_data, 2):
               return 0.0
           
           feature_bars = self._create_training_features(processed_data)
           
           if len(feature_bars) < 2:
               return 0.0
           
           # SIMPLIFIED: Basic validation before prediction
           X = feature_bars.iloc[-1:].values
           
           X_scaled = self.scaler.transform(X)
           prediction = self.model.predict(X_scaled)[0]
           
           # Track prediction distribution
           self.prediction_count += 1
           if prediction > 0:
               self.positive_predictions += 1
           elif prediction < 0:
               self.negative_predictions += 1
           else:
               self.zero_predictions += 1
                   
           # 3. 在predict方法中添加调试调用（在预测计数更新后）：
                   # NEW: Forward Return调试 - 每1000次预测执行一次
           if self.prediction_count % self.FORWARD_DEBUG_INTERVAL == 0:
               self.debug_forward_returns_analysis(processed_data)
               
           # Log distribution statistics every 1000 predictions
           if self.prediction_count % 1000 == 0:
               total = self.positive_predictions + self.negative_predictions + self.zero_predictions
               pos_pct = (self.positive_predictions / total * 100) if total > 0 else 0
               neg_pct = (self.negative_predictions / total * 100) if total > 0 else 0
               zero_pct = (self.zero_predictions / total * 100) if total > 0 else 0
               self._log(f"预测分布统计 #{self.prediction_count}: "
                        f"正数: {self.positive_predictions} ({pos_pct:.1f}%), "
                        f"负数: {self.negative_predictions} ({neg_pct:.1f}%), "
                        f"零值: {self.zero_predictions} ({zero_pct:.1f}%)")
           
           if self.prediction_count % 10 == 0:
               self._log(f"预测 #{self.prediction_count}: {prediction:.8f}")
           
           return prediction
           
       except Exception as e:
           self._log(f"预测错误: {str(e)}", "ERROR")
           return 0.0

   def _internal_train(self, raw_data):
       """FIXED: Training with enhanced data validation + 重训练计数跟踪"""
       if not self._validate_data(raw_data):
           return False
           
       try:
           self._log(f"使用 {len(raw_data)} 个数据点进行训练")
           
           processed_data = self._process_data_for_ml(raw_data)
           if not self._validate_data(processed_data):
               return False
           
           feature_bars = self._create_training_features(processed_data)
           if len(feature_bars) < self.WINDOW_LONG:
               self._log(f"特征不足: {len(feature_bars)} < {self.WINDOW_LONG}")
               return False
           
           # Manage cumulative data
           if self.cumulative_data is None:
               self.cumulative_data = feature_bars
           else:
               self.cumulative_data = pd.concat([self.cumulative_data, feature_bars], ignore_index=True)
               if len(self.cumulative_data) > self.CUMULATIVE_LIMIT:
                   self.cumulative_data = self.cumulative_data.tail(self.CUMULATIVE_LIMIT).reset_index(drop=True)
           
           # Create training data
           labels = self._create_labels(self.cumulative_data)
           
           valid_mask = labels.notna()
           X = self.cumulative_data[valid_mask].values
           y = labels[valid_mask].values
           
           if len(X) < self.MIN_TRAINING_SAMPLES:
               self._log(f"样本不足: {len(X)} < {self.MIN_TRAINING_SAMPLES}")
               return False
           
           # Train-validation split (RESTORED - was accidentally removed)
           split_idx = int(len(X) * 0.8)
           X_train, X_val = X[:split_idx], X[split_idx:]
           y_train, y_val = y[:split_idx], y[split_idx:]
           
           # SIMPLIFIED: Basic data validation before training
           self._log(f"训练数据形状: X_train{X_train.shape}, y_train{y_train.shape}")
           
           # Fit scaler and transform
           self.scaler.fit(X_train)
           X_train_scaled = self.scaler.transform(X_train)
           X_val_scaled = self.scaler.transform(X_val)
           
           # Train model with fixed parameters
           self.model = lgb.LGBMRegressor(
               n_estimators=self.LGBM_N_ESTIMATORS,
               learning_rate=self.LGBM_LEARNING_RATE,
               max_depth=self.LGBM_MAX_DEPTH,
               num_leaves=self.LGBM_NUM_LEAVES,
               min_child_samples=self.LGBM_MIN_CHILD_SAMPLES,
               subsample=0.8,
               colsample_bytree=0.8,
               random_state=42,
               verbosity=-1
           )
           
           self.model.fit(X_train_scaled, y_train)
           
           # Validate performance
           train_pred = self.model.predict(X_train_scaled)
           val_pred = self.model.predict(X_val_scaled)
           
           train_mse = np.mean((train_pred - y_train) ** 2)
           val_mse = np.mean((val_pred - y_val) ** 2)
           
           self._log(f"训练完成: 训练MSE={train_mse:.8f}, 验证MSE={val_mse:.8f}")
           
           # Update state
           self.is_trained = True
           self.last_training_size = len(self.cumulative_data)
           
           # NEW: 记录训练时的预测次数
           self.last_training_prediction_count = self.prediction_count
           self._log(f"下次重训练将在预测#{self.prediction_count + self.RETRAIN_INTERVAL_PREDICTIONS}时触发")
           
           return True
           
       except Exception as e:
           self._log(f"训练错误: {str(e)}", "ERROR")
           return False