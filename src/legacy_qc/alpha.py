# alpha.py - Enhanced: 启用做空功能 + 费用残留处理
from AlgorithmImports import *
from MyTree import MyTree
import numpy as np

# =============================================================================
# 日志控制配置 - 保持不变
# =============================================================================
ENABLE_VERBOSE_LOGGING = False    # 主开关：详细日志
ENABLE_PREDICTION_LOGS = False    # 预测日志 [PRED-RAW-120TICK]
ENABLE_BUFFER_LOGS = False        # 缓冲区日志 [BUFFER-ADD]
ENABLE_FILTER_LOGS = False        # 过滤器日志 [FILTER-*]
ENABLE_ML_PROCESS_LOGS = True     # ML处理日志 [TREE] 处理/创建
ENABLE_ALPHA_CALL_LOGS = False     # Alpha调用日志 [ALPHA] Insight #

# =============================================================================
# CENTRALIZED CONFIGURATION - All tunable parameters
# =============================================================================

# 做空功能配置 - NEW
ENABLE_SHORT_SELLING = True       # 启用做空交易
MAX_SHORT_EXPOSURE_PCT = 1.0      # 最大做空敞口（相对于组合价值）

# Fee Filter Toggle - Set to False to disable fee filtering
ENABLE_FEE_FILTER = False

# Updated Fee Threshold (as requested)
MIN_PREDICTION_THRESHOLD = 0.0001  # Lowered from 0.0003 to 0.00005

# Quantile Filter Parameters
TOP_QUANTILE = 98              # Top 2% (BUY signals)
BOTTOM_QUANTILE = 2            # Bottom 2% (SELL signals) 
EXTREMENESS_THRESHOLD = 0.3    # FIXED: Lowered from 0.8 to reasonable level

# Extremeness Filter Toggle - Set to False to disable extremeness filtering
ENABLE_EXTREMENESS_FILTER = False

# Buffer Management
BUFFER_MAX_SIZE = 1000
BUFFER_MIN_SIZE = 30
MIN_TICK_FOR_INSIGHT = 200

# Timing Parameters - ENHANCED
INSIGHT_INTERVAL_MINUTES = 2
INSIGHT_DURATION_MINUTES = 150    # CHANGED: Extended from 5 to 15 minutes

# Extended Insight Configuration - NEW
ENABLE_INSIGHT_EXTENSION = True  # Enable same-direction insight extension
MAX_INSIGHT_EXTENSIONS = 4       # Maximum number of extensions per direction

# Statistics Reporting
STATS_REPORT_INTERVAL = 25     # Every N predictions

class CNNAlphaModel(AlphaModel):
    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.btcusd = algorithm.btcusd
        
        # Timing control
        self.last_insight_time = None
        self.insight_interval = timedelta(minutes=INSIGHT_INTERVAL_MINUTES)
        
        # Extended Insight Management - NEW
        self.last_insight_direction = None
        self.current_insight_extensions = 0
        self.last_insight_creation_time = None
        
        # Prediction buffer for quantile filtering
        self.prediction_buffer = []
        
        # Diagnostic counters - protocol compliant tracking
        self.total_predictions = 0
        self.insights_generated = 0
        self.buy_insights = 0
        self.sell_insights = 0
        self.filtered_fee = 0
        self.filtered_quantile = 0
        self.filtered_extremeness = 0
        self.filtered_no_holdings = 0
        self.zero_predictions = 0
        self.valid_predictions = 0
        
        # Extended Insight Tracking - NEW
        self.insights_extended = 0
        self.insights_created_new = 0
        
        # 做空功能统计 - NEW
        self.short_insights_generated = 0
        self.short_signals_allowed = 0
        self.short_signals_blocked = 0

    # =============================================================================
    # 日志控制方法 - 保持不变
    # =============================================================================
    def _log_verbose(self, message):
        """详细日志 - 可控制"""
        if ENABLE_VERBOSE_LOGGING:
            self.algorithm.log(message)

    def _log_prediction(self, message):
        """预测相关日志"""
        if ENABLE_PREDICTION_LOGS:
            self.algorithm.log(message)

    def _log_buffer(self, message):
        """缓冲区日志"""
        if ENABLE_BUFFER_LOGS:
            self.algorithm.log(message)

    def _log_filter(self, message):
        """过滤器日志"""
        if ENABLE_FILTER_LOGS:
            self.algorithm.log(message)

    def _log_ml_process(self, message):
        """ML处理日志"""
        if ENABLE_ML_PROCESS_LOGS:
            self.algorithm.log(message)

    def _log_alpha_call(self, message):
        """Alpha调用日志"""
        if ENABLE_ALPHA_CALL_LOGS:
            self.algorithm.log(message)

    def _log_always(self, message):
        """始终记录的日志"""
        self.algorithm.log(message)

    # =============================================================================
    # 原有方法 - 保持不变
    # =============================================================================
    def _validate_tick_window(self, tick_window):
        """Single validation method for tick window"""
        return (tick_window is not None and 
                hasattr(tick_window, 'is_ready') and 
                tick_window.is_ready and 
                tick_window.count >= MIN_TICK_FOR_INSIGHT)

    def _convert_tick_data(self, tick_window):
        """Streamlined tick data conversion with error handling"""
        try:
            tick_data = []
            for i in range(min(tick_window.count, 5000)):  # Limit memory usage
                tick = tick_window[i]
                if tick is None:
                    continue
                    
                tick_data.append({
                    'Time': tick.time,
                    'Price': float(tick.price),
                    'Quantity': float(tick.quantity) if tick.quantity else 0.0,
                    'BidPrice': float(tick.bid_price) if tick.bid_price else 0.0,
                    'AskPrice': float(tick.ask_price) if tick.ask_price else 0.0,
                    'BidSize': float(tick.bid_size) if tick.bid_size else 0.0,
                    'AskSize': float(tick.ask_size) if tick.ask_size else 0.0
                })
            
            if len(tick_data) < MIN_TICK_FOR_INSIGHT:
                return None
                
            return pd.DataFrame(tick_data).set_index('Time').sort_index()
            
        except Exception as e:
            self._log_always(f"[ALPHA-ERROR] Tick转换失败: {str(e)}")
            return None

    def _calculate_quantiles(self):
        """Calculate dynamic quantiles from prediction buffer"""
        if len(self.prediction_buffer) < BUFFER_MIN_SIZE:
            return None, None
            
        buffer_array = np.array(self.prediction_buffer)
        top_threshold = np.percentile(buffer_array, TOP_QUANTILE)
        bottom_threshold = np.percentile(buffer_array, BOTTOM_QUANTILE)
        
        return top_threshold, bottom_threshold

    def _apply_filters(self, predicted_return):
        """
        增强版过滤逻辑：支持做空功能
        
        关键修改：修改Holdings Filter以支持做空交易
        """
        
        # 1. Fee Filter (optional)
        if ENABLE_FEE_FILTER and abs(predicted_return) < MIN_PREDICTION_THRESHOLD:
            self.filtered_fee += 1
            self._log_filter(f"[FILTER-FEE-120TICK] 拒绝 {predicted_return:.8f} "
                            f"(abs: {abs(predicted_return):.8f}) < {MIN_PREDICTION_THRESHOLD}")
            return None
        
        # 2. Add to buffer for quantile calculation
        self.prediction_buffer.append(predicted_return)
        if len(self.prediction_buffer) > BUFFER_MAX_SIZE:
            self.prediction_buffer.pop(0)
        
        self._log_buffer(f"[BUFFER-ADD] 添加 {predicted_return:.8f}, "
                        f"Size: {len(self.prediction_buffer)-1} -> {len(self.prediction_buffer)}")
        
        # 3. Quantile Filter
        top_threshold, bottom_threshold = self._calculate_quantiles()
        if top_threshold is None:
            self._log_filter(f"[FILTER-BUFFER] 缓冲区不足 {len(self.prediction_buffer)} < {BUFFER_MIN_SIZE}")
            return None
        
        is_top_quantile = predicted_return >= top_threshold
        is_bottom_quantile = predicted_return <= bottom_threshold
        
        if not (is_top_quantile or is_bottom_quantile):
            self.filtered_quantile += 1
            self._log_filter(f"[FILTER-QUANTILE] 拒绝: {predicted_return:.8f} 不在top/bottom {100-TOP_QUANTILE}%")
            return None
        
        # 4. Extremeness Filter (configurable)
        signal_direction = "BUY" if is_top_quantile else "SELL"
        
        if ENABLE_EXTREMENESS_FILTER:
            extremeness = self._calculate_extremeness(predicted_return, signal_direction, top_threshold, bottom_threshold)
            
            if extremeness < EXTREMENESS_THRESHOLD:
                self.filtered_extremeness += 1
                self._log_filter(f"[FILTER-EXTREME] {signal_direction} 拒绝: extremeness={extremeness:.3f} < {EXTREMENESS_THRESHOLD}")
                return None
        else:
            self._log_filter(f"[FILTER-EXTREME] 已禁用 - {signal_direction} 通过")
        
        # 5. 增强版Holdings检查：支持做空功能核心修改
        if signal_direction == "SELL":
            current_holdings = self.algorithm.portfolio[self.btcusd].quantity
            
            if not ENABLE_SHORT_SELLING and current_holdings <= 1e-6:
                # 传统逻辑：如果禁用做空，则无持仓时拒绝SELL
                self.filtered_no_holdings += 1
                self.short_signals_blocked += 1
                self._log_filter(f"[FILTER-HOLDINGS] SELL 拒绝: 做空已禁用且无持仓 ({current_holdings:.6f})")
                return None
            
            if ENABLE_SHORT_SELLING and current_holdings <= 1e-6:
                # 做空逻辑：检查是否会导致过度做空敞口
                portfolio_value = self.algorithm.portfolio.total_portfolio_value
                estimated_short_value = portfolio_value * 1.0  # 假设全仓做空
                
                if estimated_short_value > portfolio_value * MAX_SHORT_EXPOSURE_PCT:
                    self.filtered_no_holdings += 1
                    self.short_signals_blocked += 1
                    self._log_filter(f"[FILTER-HOLDINGS] SELL 拒绝: 超过最大做空敞口限制 ({MAX_SHORT_EXPOSURE_PCT:.0%})")
                    return None
                
                # 允许做空
                self.short_signals_allowed += 1
                self._log_filter(f"[FILTER-HOLDINGS] SELL 允许: 做空交易 (当前持仓: {current_holdings:.6f})")
        
        # Signal passed all filters
        extremeness = self._calculate_extremeness(predicted_return, signal_direction, top_threshold, bottom_threshold) if ENABLE_EXTREMENESS_FILTER else 1.0
        self._log_verbose(f"[QUANTILE-PASS] {signal_direction}候选: pred={predicted_return:.8f}, "
                         f"threshold={top_threshold if signal_direction == 'BUY' else bottom_threshold:.8f}, "
                         f"extremeness={'已禁用' if not ENABLE_EXTREMENESS_FILTER else f'{extremeness:.3f}'}")
        
        return signal_direction

    def _calculate_extremeness(self, predicted_return, signal_direction, top_threshold, bottom_threshold):
        """FIXED: Proper extremeness calculation"""
        buffer_array = np.array(self.prediction_buffer)
        
        if signal_direction == "BUY":
            # For BUY signals: how far above threshold compared to buffer range
            buffer_max = np.max(buffer_array)
            buffer_range = buffer_max - top_threshold
            if buffer_range <= 1e-8:
                return 1.0  # If no range, consider it extreme
            extremeness = (predicted_return - top_threshold) / buffer_range
        else:  # SELL
            # For SELL signals: how far below threshold compared to buffer range  
            buffer_min = np.min(buffer_array)
            buffer_range = bottom_threshold - buffer_min
            if buffer_range <= 1e-8:
                return 1.0  # If no range, consider it extreme
            extremeness = (bottom_threshold - predicted_return) / buffer_range
        
        return np.clip(extremeness, 0.0, 2.0)  # Cap at 2.0 for very extreme values

    def _timing_check(self):
        """Check if sufficient time has passed since last insight"""
        if self.last_insight_time is None:
            return True
            
        time_since_last = self.algorithm.time - self.last_insight_time
        return time_since_last >= self.insight_interval

    def _should_extend_insight(self, signal_direction):
        """NEW: Check if we should extend existing insight instead of creating new one"""
        if not ENABLE_INSIGHT_EXTENSION:
            return False
            
        # Check if same direction as last
        if self.last_insight_direction != signal_direction:
            return False
            
        # Check if we haven't exceeded max extensions
        if self.current_insight_extensions >= MAX_INSIGHT_EXTENSIONS:
            return False
            
        # Check if last insight was created recently (within extension window)
        if self.last_insight_creation_time is None:
            return False
            
        time_since_last_creation = self.algorithm.time - self.last_insight_creation_time
        extension_window = timedelta(minutes=INSIGHT_DURATION_MINUTES - 2)  # 2-minute buffer
        
        return time_since_last_creation < extension_window

    def _create_insight(self, direction, predicted_return):
        """Enhanced insight creation with extension logic"""
        # Check if we should extend instead of creating new
        if self._should_extend_insight(direction):
            self.insights_extended += 1
            self.current_insight_extensions += 1
            self._log_always(f"[INSIGHT-EXTENDED] {direction} #{self.insights_extended} "
                            f"(Extension #{self.current_insight_extensions})")
            return None  # Don't create new insight, extend existing
        
        # Create new insight
        weight = 1.0 if direction == "BUY" else -1.0
        insight_direction = InsightDirection.UP if direction == "BUY" else InsightDirection.DOWN
        
        insight = Insight(
            self.btcusd,                                    # symbol
            timedelta(minutes=INSIGHT_DURATION_MINUTES),    # period - extended duration
            InsightType.PRICE,                              # type
            insight_direction,                              # direction
            None,                                           # magnitude
            None,                                           # confidence
            None,                                           # source_model
            weight                                          # weight
        )
        
        # Update extension tracking
        self.last_insight_direction = direction
        self.last_insight_creation_time = self.algorithm.time
        self.current_insight_extensions = 0
        self.insights_created_new += 1
        
        return insight

    def _log_statistics(self):
        """增强版统计日志：包含做空功能统计"""
        if self.total_predictions % STATS_REPORT_INTERVAL == 0:
            self._log_always(f"[PRED-STATS] 总计: {self.total_predictions}, "
                            f"零值: {self.zero_predictions}, 有效: {self.valid_predictions}")
            self._log_always(f"[INSIGHT-STATS] 生成: {self.insights_generated} "
                            f"(BUY: {self.buy_insights}, SELL: {self.sell_insights})")
            self._log_always(f"[FILTER-STATS] 费用: {self.filtered_fee}, "
                            f"分位数: {self.filtered_quantile}, 极端性: {self.filtered_extremeness}")
            
            # NEW: 做空功能统计
            if ENABLE_SHORT_SELLING:
                self._log_always(f"[SHORT-STATS] 做空信号: {self.short_insights_generated}, "
                                f"允许: {self.short_signals_allowed}, 阻塞: {self.short_signals_blocked}")
            
            # NEW: Fee tracking
            estimated_trades = self.insights_generated * 2
            estimated_fee_rate = estimated_trades * 0.002  # 0.2% * 2
            self._log_always(f"[FEE-EST] 预计交易:{estimated_trades}, 费用率:{estimated_fee_rate:.1%}")
            
            # NEW: Extension tracking
            if ENABLE_INSIGHT_EXTENSION:
                self._log_always(f"[EXTEND-STATS] 新建:{self.insights_created_new}, "
                                f"延长:{self.insights_extended}, 持续时间:{INSIGHT_DURATION_MINUTES}分钟")
            
            self._log_always(f"[CONFIG] 做空功能: {ENABLE_SHORT_SELLING}, "
                            f"费用过滤器: {ENABLE_FEE_FILTER}, "
                            f"阈值: {MIN_PREDICTION_THRESHOLD}")
            
            # Buffer statistics
            if len(self.prediction_buffer) > 0:
                buffer_array = np.array(self.prediction_buffer)
                self._log_always(f"[BUFFER-STATS] 大小: {len(self.prediction_buffer)}, "
                                f"范围: [{np.min(buffer_array):.8f}, {np.max(buffer_array):.8f}], "
                                f"均值: {np.mean(buffer_array):.8f}, 中位数: {np.median(buffer_array):.8f}")

    def generate_tick_insights(self):
        """Enhanced insight generation with extension logic"""
        if self.algorithm.is_warming_up:
            return []
            
        # Get tick window and model
        security = self.algorithm.securities[self.btcusd]
        tick_window = getattr(security, 'tick_window', None)
        model = getattr(security, 'model', None)
        
        # Validate prerequisites
        if not self._validate_tick_window(tick_window) or model is None:
            return []
        
        try:
            # Convert tick data
            raw_data = self._convert_tick_data(tick_window)
            if raw_data is None:
                return []
            
            # Get prediction
            predicted_return = model.predict(raw_data, self._log_ml_process)
            if predicted_return is None:
                return []
            
            # Track prediction statistics
            self.total_predictions += 1
            if predicted_return == 0.0:
                self.zero_predictions += 1
            else:
                self.valid_predictions += 1
                
            self._log_prediction(f"[PRED-RAW-120TICK] #{self.total_predictions}: {predicted_return:.8f}")
            
            # Apply filtering pipeline
            signal_direction = self._apply_filters(predicted_return)
            if signal_direction is None:
                return []
            
            # Create or extend insight
            insight = self._create_insight(signal_direction, predicted_return)
            
            # Handle extension vs new creation
            if insight is None:
                # Insight was extended, not created
                return []
            
            # New insight created
            self.insights_generated += 1
            
            if signal_direction == "BUY":
                self.buy_insights += 1
            else:
                self.sell_insights += 1
                self.short_insights_generated += 1  # NEW: 统计做空信号
            
            self._log_always(f"[INSIGHT-GENERATED] {signal_direction} #{self.insights_generated}, "
                            f"权重: {insight.weight}, 持续时间: {INSIGHT_DURATION_MINUTES}分钟")
            
            # Log periodic statistics
            self._log_statistics()
            
            return [insight]
            
        except Exception as e:
            self._log_always(f"[ALPHA-ERROR] Insight生成失败: {str(e)}")
            return []

    def update(self, algorithm, slice):
        """FIXED: 恢复旧版本的简单timing逻辑"""
        # Validate slice data
        if slice is None or not slice.ticks or not slice.ticks.contains_key(self.btcusd):
            return []
            
        # Add ticks to window
        ticks = slice.ticks[self.btcusd]
        if ticks and len(ticks) > 0:
            security = algorithm.securities[self.btcusd]
            tick_window = getattr(security, 'tick_window', None)
            
            if tick_window is not None:
                try:
                    for tick in ticks:
                        if tick is not None:
                            tick_window.add(tick)
                except Exception as e:
                    self._log_always(f"[ALPHA] Tick添加错误: {str(e)}")
                    return []
        
        # FIXED: 恢复旧版本的timing逻辑 - 在update中处理所有timing控制
        current_time = algorithm.time
        if (not self.last_insight_time or 
            current_time - self.last_insight_time >= self.insight_interval):
            
            # 更新时间在调用之前（旧版本逻辑）
            self.last_insight_time = current_time
            self._log_alpha_call(f"[ALPHA] Insight #{self.total_predictions + 1}, Buffer: {len(self.prediction_buffer)}")
            return self.generate_tick_insights()
            
        return []

    def on_securities_changed(self, algorithm, changes):
        """Initialize securities with required components"""
        try:
            for added in changes.added_securities:
                # Initialize tick window
                if not hasattr(added, 'tick_window'):
                    added.tick_window = RollingWindow[Tick](12000)
                    
                # Initialize ML model
                if not hasattr(added, 'model'):
                    added.model = MyTree()
                    
                self._log_always(f"[ALPHA] 证券 {added.symbol} 已初始化tick_window和MyTree模型")
                
            for removed in changes.removed_securities:
                # Clean up attributes safely
                for attr in ['tick_window', 'model']:
                    if hasattr(removed, attr):
                        try:
                            delattr(removed, attr)
                        except:
                            pass
                            
        except Exception as e:
            self._log_always(f"[ALPHA] 证券变更错误: {str(e)}")