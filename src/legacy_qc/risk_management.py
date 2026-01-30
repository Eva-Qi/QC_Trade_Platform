# risk_management.py - Enhanced with Trade Logger
from AlgorithmImports import *

# =============================================================================
# CENTRALIZED CONFIGURATION - Risk Management Parameters
# =============================================================================
STOP_LOSS_PERCENT = 0.01       # 1% stop loss threshold
TAKE_PROFIT_PERCENT = 0.03     # 5% take profit threshold
RISK_STATS_REPORT_INTERVAL = 10000  # 报告频率
MIN_POSITION_VALUE = 5e-5      # 0.0001 BTC - Minimum position size to track (accounts for trading fees)

# NEW: Trade Logger Configuration
TRADE_LOG_REPORT_INTERVAL = 5   # 每5笔交易报告一次统计
COMPREHENSIVE_REPORT_INTERVAL = 20  # 每20笔交易生成综合报告

class TradeLogger:
    """
    交易日志记录器 - 追踪每笔完整交易的盈亏
    
    功能：
    1. 记录开仓和平仓信息
    2. 计算每笔交易的盈亏百分比和绝对金额
    3. 维护胜率统计
    4. 处理方向变化时的交易配对逻辑
    5. NEW: 计算交易费用影响
    """
    
    def __init__(self):
        # 当前活跃交易
        self.active_trade = None
        
        # 已完成交易列表
        self.completed_trades = []
        
        # 统计数据 - 毛盈亏（不含费用）
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.breakeven_trades = 0
        self.total_pnl_pct = 0.0
        self.total_pnl_absolute = 0.0
        
        # NEW: 净盈亏统计（含费用）
        self.winning_trades_net = 0
        self.losing_trades_net = 0
        self.breakeven_trades_net = 0
        self.total_pnl_absolute_net = 0.0
        self.total_fees_paid = 0.0
        
        # 最大盈亏记录
        self.max_win_pct = 0.0
        self.max_loss_pct = 0.0
        self.max_win_absolute = 0.0
        self.max_loss_absolute = 0.0
        
        # NEW: 最大净盈亏记录
        self.max_win_absolute_net = 0.0
        self.max_loss_absolute_net = 0.0
        
        # 交易费用配置
        self.trading_fee_rate = 0.002  # 0.2% per trade
        
    def start_trade(self, symbol, direction, entry_price, quantity, entry_time, algorithm):
        """开始新交易或处理方向变化 - 增强边缘案例处理"""
        
        # 如果有活跃交易且方向不同，先平仓现有交易
        if self.active_trade and self.active_trade['direction'] != direction:
            # 计算需要平仓的数量：取当前持仓和新持仓数量的最小值
            close_quantity = min(self.active_trade['quantity'], abs(quantity))
            
            # 平仓部分或全部现有交易
            self._close_partial_trade(entry_price, entry_time, algorithm, "方向变化", close_quantity)
            
            # 检查是否还有剩余仓位
            remaining_old_quantity = self.active_trade['quantity'] - close_quantity if self.active_trade else 0
            remaining_new_quantity = abs(quantity) - close_quantity
            
            algorithm.log(f"[TRADE-LOG] 方向变化处理: 平仓{close_quantity:.6f}, "
                         f"剩余旧仓位:{remaining_old_quantity:.6f}, 剩余新仓位:{remaining_new_quantity:.6f}")
            
            # 如果新交易还有剩余数量，创建新的活跃交易
            if remaining_new_quantity > 1e-8:
                self.active_trade = {
                    'symbol': symbol,
                    'direction': direction,
                    'entry_price': entry_price,
                    'quantity': remaining_new_quantity,
                    'entry_time': entry_time,
                    'last_update_time': entry_time
                }
                algorithm.log(f"[TRADE-LOG] 开仓 {direction}: {remaining_new_quantity:.6f} {symbol} @ ${entry_price:.2f}")
            else:
                # 完全对冲，无剩余仓位
                self.active_trade = None
                algorithm.log(f"[TRADE-LOG] 完全对冲: 无剩余仓位")
            return
        
        # 如果有活跃交易且方向相同，检查是否需要更新数量
        if self.active_trade and self.active_trade['direction'] == direction:
            # 同方向，更新数量（加仓情况）
            old_quantity = self.active_trade['quantity']
            old_entry_price = self.active_trade['entry_price']
            
            # 计算加权平均入场价
            total_value = old_quantity * old_entry_price + abs(quantity) * entry_price
            total_quantity = old_quantity + abs(quantity)
            new_avg_price = total_value / total_quantity if total_quantity > 0 else entry_price
            
            self.active_trade['quantity'] = total_quantity
            self.active_trade['entry_price'] = new_avg_price
            self.active_trade['last_update_time'] = entry_time
            
            algorithm.log(f"[TRADE-LOG] 加仓 {direction}: 数量 {old_quantity:.6f} → {total_quantity:.6f}, "
                         f"平均价格 ${old_entry_price:.2f} → ${new_avg_price:.2f}")
            return
            
        # 开始新交易
        self.active_trade = {
            'symbol': symbol,
            'direction': direction,
            'entry_price': entry_price,
            'quantity': abs(quantity),
            'entry_time': entry_time,
            'last_update_time': entry_time
        }
        
        algorithm.log(f"[TRADE-LOG] 开仓 {direction}: {abs(quantity):.6f} {symbol} @ ${entry_price:.2f}")
    
    def close_trade(self, exit_price, exit_time, algorithm, reason="手动平仓"):
        """平仓当前活跃交易"""
        if self.active_trade:
            self._close_active_trade(exit_price, exit_time, algorithm, reason)
    
    def _close_partial_trade(self, exit_price, exit_time, algorithm, reason, close_quantity=None):
        """内部方法：部分或全部平仓活跃交易"""
        if not self.active_trade:
            return
            
        trade = self.active_trade
        actual_close_quantity = close_quantity if close_quantity else trade['quantity']
        
        # 计算价格变化百分比
        if trade['direction'] == "LONG":
            price_change_pct = (exit_price - trade['entry_price']) / trade['entry_price']
        else:  # SHORT
            price_change_pct = (trade['entry_price'] - exit_price) / trade['entry_price']
        
        # FIXED: 正确的盈亏计算 - 统一使用USD单位
        if trade['direction'] == "LONG":
            absolute_pnl_usd = actual_close_quantity * (exit_price - trade['entry_price'])
        else:  # SHORT
            absolute_pnl_usd = actual_close_quantity * (trade['entry_price'] - exit_price)
        
        # ENHANCED: 更精确的交易费用计算
        # 开仓费用基于入场价格，平仓费用基于出场价格
        open_fee_btc = actual_close_quantity * self.trading_fee_rate    # 0.2%
        close_fee_btc = actual_close_quantity * self.trading_fee_rate   # 0.2%
        total_fees_btc = open_fee_btc + close_fee_btc                   # 0.4%
        
        # 转换费用为USD - 分别按开仓和平仓价格计算
        open_fee_usd = open_fee_btc * trade['entry_price']
        close_fee_usd = close_fee_btc * exit_price  
        total_fees_usd = open_fee_usd + close_fee_usd
        
        # 净盈亏 = USD盈亏 - USD费用
        net_pnl_usd = absolute_pnl_usd - total_fees_usd
        
        # DEBUG: 详细费用追踪
        algorithm.log(f"[DEBUG-FEES] 数量:{actual_close_quantity:.6f} BTC, "
                     f"开仓费:${open_fee_usd:.2f}({open_fee_btc:.6f}BTC@${trade['entry_price']:.2f}), "
                     f"平仓费:${close_fee_usd:.2f}({close_fee_btc:.6f}BTC@${exit_price:.2f})")
        algorithm.log(f"[DEBUG-PNL] 价差:${exit_price - trade['entry_price']:.2f}, "
                     f"毛PnL:${absolute_pnl_usd:.2f}, 总费用:${total_fees_usd:.2f}, "
                     f"净PnL:${net_pnl_usd:.2f}")
        
        # 记录完成的交易 - 增强版包含详细费用信息
        completed_trade = {
            'symbol': trade['symbol'],
            'direction': trade['direction'],
            'entry_price': trade['entry_price'],
            'exit_price': exit_price,
            'quantity': actual_close_quantity,
            'entry_time': trade['entry_time'],
            'exit_time': exit_time,
            'duration': exit_time - trade['entry_time'],
            'price_change_pct': price_change_pct,
            'absolute_pnl_usd': absolute_pnl_usd,           # USD单位
            'open_fee_btc': open_fee_btc,                   # 开仓费用BTC
            'close_fee_btc': close_fee_btc,                 # 平仓费用BTC
            'open_fee_usd': open_fee_usd,                   # 开仓费用USD
            'close_fee_usd': close_fee_usd,                 # 平仓费用USD
            'total_fees_btc': total_fees_btc,               # 总费用BTC
            'total_fees_usd': total_fees_usd,               # 总费用USD
            'net_pnl_usd': net_pnl_usd,                     # 净盈亏USD
            'reason': reason
        }
        
        self.completed_trades.append(completed_trade)
        
        # 更新统计 - 使用USD单位
        self.total_trades += 1
        self.total_pnl_pct += price_change_pct
        self.total_pnl_absolute += absolute_pnl_usd           # 改为USD
        self.total_pnl_absolute_net += net_pnl_usd            # 改为USD
        self.total_fees_paid += total_fees_usd                # 改为USD显示
        
        # 分类交易结果 - 毛盈亏（基于USD）
        if price_change_pct > 0.001:  # > 0.1% 视为盈利
            self.winning_trades += 1
            if price_change_pct > self.max_win_pct:
                self.max_win_pct = price_change_pct
            if absolute_pnl_usd > self.max_win_absolute:
                self.max_win_absolute = absolute_pnl_usd
        elif price_change_pct < -0.001:  # < -0.1% 视为亏损
            self.losing_trades += 1
            if price_change_pct < self.max_loss_pct:
                self.max_loss_pct = price_change_pct
            if absolute_pnl_usd < self.max_loss_absolute:
                self.max_loss_absolute = absolute_pnl_usd
        else:
            self.breakeven_trades += 1
        
        # NEW: 分类交易结果 - 净盈亏（基于USD）
        if net_pnl_usd > 1.0:  # 净盈利 > $1
            self.winning_trades_net += 1
            if net_pnl_usd > self.max_win_absolute_net:
                self.max_win_absolute_net = net_pnl_usd
        elif net_pnl_usd < -1.0:  # 净亏损 < -$1
            self.losing_trades_net += 1
            if net_pnl_usd < self.max_loss_absolute_net:
                self.max_loss_absolute_net = net_pnl_usd
        else:
            self.breakeven_trades_net += 1
        
        # ENHANCED: 交易日志 - 显示开仓和平仓费用详情
        pnl_sign = "+" if price_change_pct >= 0 else ""
        net_pnl_sign = "+" if net_pnl_usd >= 0 else ""
        algorithm.log(f"[TRADE-LOG] 平仓 {trade['direction']}: {actual_close_quantity:.6f} {trade['symbol']} "
                     f"${trade['entry_price']:.2f} → ${exit_price:.2f} "
                     f"({pnl_sign}{price_change_pct*100:.2f}%) "
                     f"毛PnL: {pnl_sign}${absolute_pnl_usd:.2f} [{reason}]")
        
        # ENHANCED: 详细费用日志 - 分别显示开仓和平仓费用
        algorithm.log(f"[TRADE-FEE] 开仓费用: ${open_fee_usd:.2f}, 平仓费用: ${close_fee_usd:.2f}, "
                     f"总费用: ${total_fees_usd:.2f} (0.2%+0.2%=0.4%), "
                     f"净PnL: {net_pnl_sign}${net_pnl_usd:.2f}")
        
        # 更新活跃交易数量
        if close_quantity and close_quantity < trade['quantity']:
            # 部分平仓，更新剩余数量
            self.active_trade['quantity'] -= actual_close_quantity
            algorithm.log(f"[TRADE-LOG] 部分平仓: 剩余 {self.active_trade['quantity']:.6f} {trade['direction']}")
        else:
            # 完全平仓
            self.active_trade = None
        
        # 定期报告统计
        if self.total_trades % TRADE_LOG_REPORT_INTERVAL == 0:
            self._report_statistics(algorithm)
        
        # NEW: 每20笔交易生成综合报告
        if self.total_trades % COMPREHENSIVE_REPORT_INTERVAL == 0:
            self._generate_comprehensive_report(algorithm)
    
    def _close_active_trade(self, exit_price, exit_time, algorithm, reason):
        """内部方法：完全平仓活跃交易"""
        self._close_partial_trade(exit_price, exit_time, algorithm, reason)
    
    def _report_statistics(self, algorithm):
        """报告交易统计 - 增强版包含详细分布分析"""
        if self.total_trades == 0:
            return
            
        # 基础统计
        win_rate = (self.winning_trades / self.total_trades) * 100
        win_rate_net = (self.winning_trades_net / self.total_trades) * 100
        avg_pnl_pct = (self.total_pnl_pct / self.total_trades) * 100
        avg_pnl_absolute = self.total_pnl_absolute / self.total_trades
        avg_pnl_absolute_net = self.total_pnl_absolute_net / self.total_trades
        avg_fees_per_trade = self.total_fees_paid / self.total_trades
        
        algorithm.log("=" * 70)
        algorithm.log(f"[TRADE-STATS] 交易统计报告 (总交易: {self.total_trades})")
        
        # 毛盈亏统计（USD单位）
        algorithm.log(f"[TRADE-STATS] 毛胜率: {win_rate:.1f}% "
                     f"(胜: {self.winning_trades}, 负: {self.losing_trades}, 平: {self.breakeven_trades})")
        algorithm.log(f"[TRADE-STATS] 毛盈亏: 平均{avg_pnl_pct:+.2f}% / ${avg_pnl_absolute:+.2f}, "
                     f"累积{self.total_pnl_pct*100:+.2f}% / ${self.total_pnl_absolute:+.2f}")
        algorithm.log(f"[TRADE-STATS] 毛极值: 最大盈利+{self.max_win_pct*100:.2f}% / +${self.max_win_absolute:.2f}, "
                     f"最大亏损{self.max_loss_pct*100:.2f}% / ${self.max_loss_absolute:.2f}")
        
        # 净盈亏统计（USD单位）
        algorithm.log(f"[TRADE-STATS-NET] 净胜率: {win_rate_net:.1f}% "
                     f"(胜: {self.winning_trades_net}, 负: {self.losing_trades_net}, 平: {self.breakeven_trades_net})")
        algorithm.log(f"[TRADE-STATS-NET] 净盈亏: 平均${avg_pnl_absolute_net:+.2f}, "
                     f"累积${self.total_pnl_absolute_net:+.2f}")
        algorithm.log(f"[TRADE-STATS-NET] 净极值: 最大盈利+${self.max_win_absolute_net:.2f}, "
                     f"最大亏损${self.max_loss_absolute_net:.2f}")
        
        # 费用统计
        algorithm.log(f"[TRADE-FEES] 费用: 总计${self.total_fees_paid:.2f}, "
                     f"平均${avg_fees_per_trade:.2f}/交易 (0.4%费率验证)")
        
        # 费用影响分析
        if abs(self.total_pnl_absolute) > 1e-2:
            fee_impact_pct = (self.total_fees_paid / abs(self.total_pnl_absolute)) * 100
            algorithm.log(f"[TRADE-IMPACT] 费用影响: ${self.total_fees_paid:.2f} "
                         f"({fee_impact_pct:.1f}% 相对毛盈亏)")
        
        # NEW: 详细分布分析
        self._report_detailed_distribution(algorithm)
        
        algorithm.log("=" * 70)
    
    def _report_detailed_distribution(self, algorithm):
        """NEW: 详细的交易分布分析"""
        if len(self.completed_trades) == 0:
            return
            
        algorithm.log("--- 交易分布详细分析 ---")
        
        # 提取关键数据
        pnl_values = [trade['net_pnl_usd'] for trade in self.completed_trades]
        pct_values = [trade['price_change_pct'] * 100 for trade in self.completed_trades]
        durations = [trade['duration'].total_seconds() / 60 for trade in self.completed_trades]  # 转换为分钟
        
        # 盈亏分布分析
        winning_pnl = [pnl for pnl in pnl_values if pnl > 1.0]
        losing_pnl = [pnl for pnl in pnl_values if pnl < -1.0]
        
        algorithm.log(f"[DIST-PNL] 盈利交易分布: {len(winning_pnl)}笔")
        if winning_pnl:
            algorithm.log(f"  平均盈利: ${sum(winning_pnl)/len(winning_pnl):.2f}, "
                         f"最大: ${max(winning_pnl):.2f}, 最小: ${min(winning_pnl):.2f}")
        
        algorithm.log(f"[DIST-PNL] 亏损交易分布: {len(losing_pnl)}笔")
        if losing_pnl:
            algorithm.log(f"  平均亏损: ${sum(losing_pnl)/len(losing_pnl):.2f}, "
                         f"最大: ${min(losing_pnl):.2f}, 最小: ${max(losing_pnl):.2f}")
        
        # 百分比收益分布
        algorithm.log(f"[DIST-PCT] 百分比收益分布:")
        pct_ranges = [
            (">+2%", [p for p in pct_values if p > 2.0]),
            ("+1%~+2%", [p for p in pct_values if 1.0 <= p <= 2.0]),
            ("+0.5%~+1%", [p for p in pct_values if 0.5 <= p < 1.0]),
            ("±0.5%", [p for p in pct_values if -0.5 <= p < 0.5]),
            ("-0.5%~-1%", [p for p in pct_values if -1.0 <= p < -0.5]),
            ("-1%~-2%", [p for p in pct_values if -2.0 <= p < -1.0]),
            ("<-2%", [p for p in pct_values if p < -2.0])
        ]
        
        for range_name, range_values in pct_ranges:
            count = len(range_values)
            if count > 0:
                pct = (count / len(pct_values)) * 100
                avg = sum(range_values) / count
                algorithm.log(f"  {range_name}: {count}笔 ({pct:.1f}%), 平均{avg:+.2f}%")
        
        # 交易时长分析
        if durations:
            avg_duration = sum(durations) / len(durations)
            algorithm.log(f"[DIST-TIME] 交易时长: 平均{avg_duration:.1f}分钟, "
                         f"最长{max(durations):.1f}分钟, 最短{min(durations):.1f}分钟")
        
        # 方向分析
        long_trades = [t for t in self.completed_trades if t['direction'] == 'LONG']
        short_trades = [t for t in self.completed_trades if t['direction'] == 'SHORT']
        
        algorithm.log(f"[DIST-DIR] 方向分布: LONG {len(long_trades)}笔, SHORT {len(short_trades)}笔")
        
        if long_trades:
            long_pnl = sum([t['net_pnl_usd'] for t in long_trades])
            algorithm.log(f"  LONG累积净PnL: ${long_pnl:.2f}")
        
        if short_trades:
            short_pnl = sum([t['net_pnl_usd'] for t in short_trades])
            algorithm.log(f"  SHORT累积净PnL: ${short_pnl:.2f}")
        
        # 平仓原因分析
        reasons = {}
        for trade in self.completed_trades:
            reason = trade['reason']
            if reason not in reasons:
                reasons[reason] = 0
            reasons[reason] += 1
        
        algorithm.log(f"[DIST-REASON] 平仓原因分布:")
        for reason, count in reasons.items():
            pct = (count / len(self.completed_trades)) * 100
            algorithm.log(f"  {reason}: {count}笔 ({pct:.1f}%)")
    
    def _generate_comprehensive_report(self, algorithm):
        """NEW: 每20笔交易生成的综合报告"""
        if self.total_trades == 0:
            return
            
        algorithm.log("="*80)
        algorithm.log(f"[COMPREHENSIVE-REPORT] 综合交易报告 - 第{self.total_trades}笔交易里程碑")
        algorithm.log("="*80)
        
        # 核心绩效指标
        win_rate_gross = (self.winning_trades / self.total_trades) * 100
        win_rate_net = (self.winning_trades_net / self.total_trades) * 100
        avg_pnl_net = self.total_pnl_absolute_net / self.total_trades
        
        algorithm.log(f"[CORE-METRICS] 核心指标概览:")
        algorithm.log(f"   总交易: {self.total_trades}笔")
        algorithm.log(f"   毛胜率: {win_rate_gross:.1f}% | 净胜率: {win_rate_net:.1f}%")
        algorithm.log(f"   总PnL: ${self.total_pnl_absolute_net:+,.2f} | 平均: ${avg_pnl_net:+.2f}/笔")
        algorithm.log(f"   总费用: ${self.total_fees_paid:,.2f} | 平均: ${self.total_fees_paid/self.total_trades:.2f}/笔")
        
        # 详细胜负分布
        algorithm.log(f"[WIN-LOSS-DIST] 胜负分布:")
        algorithm.log(f"   净盈利: {self.winning_trades_net}笔 ({win_rate_net:.1f}%)")
        algorithm.log(f"   净亏损: {self.losing_trades_net}笔 ({(self.losing_trades_net/self.total_trades)*100:.1f}%)")
        algorithm.log(f"   持平: {self.breakeven_trades_net}笔 ({(self.breakeven_trades_net/self.total_trades)*100:.1f}%)")
        
        # 盈亏极值
        algorithm.log(f"[PNL-EXTREMES] 盈亏极值:")
        algorithm.log(f"[PNL-EXTREMES]    最大盈利: ${self.max_win_absolute_net:+.2f}")
        algorithm.log(f"[PNL-EXTREMES]    最大亏损: ${self.max_loss_absolute_net:+.2f}")
        if self.max_loss_absolute_net != 0:
            algorithm.log(f"[PNL-EXTREMES]    盈亏比: {abs(self.max_win_absolute_net/self.max_loss_absolute_net):.2f}:1")
        else:
            algorithm.log(f"[PNL-EXTREMES]    盈亏比: N/A")
        
        # 百分比收益分析
        self._report_percentage_distribution(algorithm)
        
        # 费用效率分析
        algorithm.log(f"[FEE-EFFICIENCY] 费用效率:")
        if abs(self.total_pnl_absolute) > 1e-2:
            fee_impact = (self.total_fees_paid / abs(self.total_pnl_absolute)) * 100
            algorithm.log(f"[FEE-EFFICIENCY]    费用占毛PnL: {fee_impact:.1f}%")
        else:
            algorithm.log(f"[FEE-EFFICIENCY]    费用占毛PnL: N/A (毛PnL接近零)")
        algorithm.log(f"[FEE-EFFICIENCY]    平均费用率: 0.4%")
            
        # 交易方向分析
        self._report_direction_analysis(algorithm)
        
        algorithm.log("="*80)
    
    def _report_percentage_distribution(self, algorithm):
        """报告百分比收益分布"""
        algorithm.log(f"[PCT-DISTRIBUTION] 收益百分比分布:")
        
        if len(self.completed_trades) == 0:
            algorithm.log(f"[PCT-DISTRIBUTION]    无交易数据")
            return
            
        pct_values = [trade['price_change_pct'] * 100 for trade in self.completed_trades]
        algorithm.log(f"[PCT-DISTRIBUTION] 分析{len(pct_values)}笔交易的收益分布")
        
        # 定义收益区间
        ranges = [
            (">+2%", lambda x: x > 2.0),
            ("+1%~+2%", lambda x: 1.0 <= x <= 2.0),
            ("+0.5%~+1%", lambda x: 0.5 <= x < 1.0),
            ("+0.1%~+0.5%", lambda x: 0.1 <= x < 0.5),
            ("±0.1%", lambda x: -0.1 <= x < 0.1),
            ("-0.1%~-0.5%", lambda x: -0.5 <= x < -0.1),
            ("-0.5%~-1%", lambda x: -1.0 <= x < -0.5),
            ("-1%~-2%", lambda x: -2.0 <= x < -1.0),
            ("<-2%", lambda x: x < -2.0)
        ]
        
        for range_name, condition in ranges:
            matching_values = [p for p in pct_values if condition(p)]
            if matching_values:
                count = len(matching_values)
                pct = (count / len(pct_values)) * 100
                avg = sum(matching_values) / count
                algorithm.log(f"[PCT-DISTRIBUTION]    {range_name}: {count}笔 ({pct:.1f}%) 平均{avg:+.2f}%")
        
        # 如果没有任何范围有数据，输出一个说明
        total_displayed = sum(1 for range_name, condition in ranges if any(condition(p) for p in pct_values))
        if total_displayed == 0:
            algorithm.log(f"[PCT-DISTRIBUTION]    所有交易都在极小范围内，无显著分布")
    
    def _report_direction_analysis(self, algorithm):
        """报告交易方向分析"""
        algorithm.log(f"[DIRECTION-ANALYSIS] 方向分析:")
        
        if len(self.completed_trades) == 0:
            algorithm.log(f"[DIRECTION-ANALYSIS]    无交易数据")
            return
            
        long_trades = [t for t in self.completed_trades if t['direction'] == 'LONG']
        short_trades = [t for t in self.completed_trades if t['direction'] == 'SHORT']
        
        algorithm.log(f"[DIRECTION-ANALYSIS]    LONG交易: {len(long_trades)}笔")
        if long_trades:
            long_pnl = sum([t['net_pnl_usd'] for t in long_trades])
            long_wins = len([t for t in long_trades if t['net_pnl_usd'] > 1.0])
            long_win_rate = (long_wins / len(long_trades)) * 100
            algorithm.log(f"[DIRECTION-ANALYSIS]      净PnL: ${long_pnl:+.2f} | 胜率: {long_win_rate:.1f}%")
        else:
            algorithm.log(f"[DIRECTION-ANALYSIS]      无LONG交易")
        
        algorithm.log(f"[DIRECTION-ANALYSIS]    SHORT交易: {len(short_trades)}笔")
        if short_trades:
            short_pnl = sum([t['net_pnl_usd'] for t in short_trades])
            short_wins = len([t for t in short_trades if t['net_pnl_usd'] > 1.0])
            short_win_rate = (short_wins / len(short_trades)) * 100
            algorithm.log(f"[DIRECTION-ANALYSIS]      净PnL: ${short_pnl:+.2f} | 胜率: {short_win_rate:.1f}%")
        else:
            algorithm.log(f"[DIRECTION-ANALYSIS]      无SHORT交易")
    
    def get_current_trade_info(self):
        """获取当前活跃交易信息"""
        return self.active_trade.copy() if self.active_trade else None


class StopLossTakeProfitRiskModel(RiskManagementModel):
    """
    增强版止盈止损风险管理模型 + 交易日志
    
    新增功能：
    1. 集成TradeLogger追踪每笔交易盈亏
    2. 在位置变化时自动记录交易开始/结束
    3. 提供详细的交易统计报告
    """
    
    def __init__(self, algorithm):
        # 简化的状态跟踪
        self.position_states = {}  # symbol -> PositionState
        
        # 性能计数器
        self.stop_loss_triggered = 0
        self.take_profit_triggered = 0
        self.total_risk_checks = 0
        self.positions_created = 0
        self.positions_closed = 0
        self.btcusd = algorithm.btcusd
        
        # NEW: 交易日志记录器
        self.trade_logger = TradeLogger()
        
    def manage_risk(self, algorithm, targets):
        """
        简化版本：直接处理BTCUSD，添加执行验证日志
        """
        self.total_risk_checks += 1
        
        # 直接使用BTCUSD symbol，就像alpha.py那样
        btcusd = self.btcusd
        current_holdings = algorithm.portfolio[btcusd].quantity
        
        # 检查是否有实际持仓 (考虑交易费用残留)
        has_position = abs(current_holdings) > MIN_POSITION_VALUE
        
        if not has_position:
            # 清理状态 - 添加费用残留清理日志
            if btcusd in self.position_states:
                algorithm.log(f"[RISK-FEE-CLEANUP] 清理费用残留持仓: {current_holdings:.6f} BTC")
                
                # NEW: 如果有活跃交易，平仓记录
                current_price = algorithm.securities[btcusd].price
                if current_price > 0:
                    self.trade_logger.close_trade(current_price, algorithm.time, algorithm, "费用残留清理")
                
                self._close_position(algorithm, btcusd)
            self._report_risk_statistics(algorithm)
            return []
        
        # 有持仓：更新状态并检查风险
        self._update_position_state(algorithm, btcusd)
        risk_target = self._check_risk_conditions(algorithm, btcusd)
        
        if risk_target:
            # 修复：正确的日志显示
            algorithm.log(f"[RISK-TARGET] 生成平仓目标: symbol={btcusd}, weight=0.0")
            self._report_risk_statistics(algorithm)
            return [risk_target]
        
        self._report_risk_statistics(algorithm)
        return []
    
    def _close_position(self, algorithm, symbol):
        """清理位置状态"""
        if symbol not in self.position_states:
            return
            
        position_state = self.position_states[symbol]
        
        if position_state.is_active:
            self.positions_closed += 1
            algorithm.log(f"[RISK-CLOSE] 持仓平仓: {symbol}")
        
        del self.position_states[symbol]
    
    def _update_position_state(self, algorithm, symbol):
        """更新特定证券的持仓状态 + 交易日志记录"""
        current_holdings = algorithm.portfolio[symbol].quantity
        current_price = algorithm.securities[symbol].price
        
        # 检查价格有效性
        if current_price <= 0:
            return
        
        # 获取或创建位置状态
        if symbol not in self.position_states:
            self.position_states[symbol] = PositionState()
        
        position_state = self.position_states[symbol]
        
        # 检查持仓是否发生重大变化
        holdings_changed = abs(current_holdings - position_state.current_holdings) > MIN_POSITION_VALUE
        
        if holdings_changed:
            self._handle_position_change(algorithm, symbol, current_holdings, current_price, position_state)
        
        # 更新当前状态
        position_state.current_holdings = current_holdings
        position_state.current_price = current_price
    
    def _handle_position_change(self, algorithm, symbol, new_holdings, current_price, position_state):
        """处理持仓变化 + 交易日志记录"""
        # 确定新的持仓方向
        new_direction = "LONG" if new_holdings > 0 else "SHORT"
        
        # 检查是否是新建仓位或方向变化
        if not position_state.is_active or new_direction != position_state.direction:
            if position_state.is_active and new_direction != position_state.direction:
                algorithm.log(f"[RISK-DIRECTION-CHANGE] {symbol}: {position_state.direction} → {new_direction}")
            
            # NEW: 记录交易开始（处理方向变化的复杂逻辑）
            self.trade_logger.start_trade(
                symbol=symbol,
                direction=new_direction,
                entry_price=current_price,
                quantity=new_holdings,
                entry_time=algorithm.time,
                algorithm=algorithm
            )
            
            # 更新仓位状态
            position_state.is_active = True
            position_state.direction = new_direction
            position_state.entry_price = current_price
            position_state.entry_time = algorithm.time
            self.positions_created += 1
            
            algorithm.log(f"[RISK-TRACK] 新建仓位: {symbol} {new_direction} @ ${current_price:.2f}")
    
    def _check_risk_conditions(self, algorithm, symbol):
        """
        检查特定证券的止盈止损条件 + 交易日志记录
        
        关键修复：使用正确的PortfolioTarget API
        """
        if symbol not in self.position_states:
            return None
            
        position_state = self.position_states[symbol]
        
        if not position_state.is_active or position_state.entry_price <= 0:
            return None
        
        # 计算价格变化百分比
        price_change_pct = (position_state.current_price - position_state.entry_price) / position_state.entry_price
        
        if position_state.direction == "LONG":
            # LONG持仓：价格下跌止损，价格上涨止盈
            if price_change_pct <= -STOP_LOSS_PERCENT:
                self.stop_loss_triggered += 1
                algorithm.log(f"[RISK-STOP-LOSS] {symbol}触发: "
                             f"Entry: ${position_state.entry_price:.2f} → Current: ${position_state.current_price:.2f} "
                             f"({price_change_pct*100:+.2f}%)")
                
                # NEW: 记录交易结束
                self.trade_logger.close_trade(
                    exit_price=position_state.current_price,
                    exit_time=algorithm.time,
                    algorithm=algorithm,
                    reason="止损"
                )
                
                return PortfolioTarget(symbol, 0.0)
                
            elif price_change_pct >= TAKE_PROFIT_PERCENT:
                self.take_profit_triggered += 1
                algorithm.log(f"[RISK-TAKE-PROFIT] {symbol}触发: "
                             f"Entry: ${position_state.entry_price:.2f} → Current: ${position_state.current_price:.2f} "
                             f"({price_change_pct*100:+.2f}%)")
                
                # NEW: 记录交易结束
                self.trade_logger.close_trade(
                    exit_price=position_state.current_price,
                    exit_time=algorithm.time,
                    algorithm=algorithm,
                    reason="止盈"
                )
                
                return PortfolioTarget(symbol, 0.0)
                
        elif position_state.direction == "SHORT":
            # SHORT持仓：价格上涨止损，价格下跌止盈
            if price_change_pct >= STOP_LOSS_PERCENT:
                self.stop_loss_triggered += 1
                algorithm.log(f"[RISK-STOP-LOSS] {symbol}触发: "
                             f"Entry: ${position_state.entry_price:.2f} → Current: ${position_state.current_price:.2f} "
                             f"({price_change_pct*100:+.2f}%)")
                
                # NEW: 记录交易结束
                self.trade_logger.close_trade(
                    exit_price=position_state.current_price,
                    exit_time=algorithm.time,
                    algorithm=algorithm,
                    reason="止损"
                )
                
                return PortfolioTarget(symbol, 0.0)
                
            elif price_change_pct <= -TAKE_PROFIT_PERCENT:
                self.take_profit_triggered += 1
                algorithm.log(f"[RISK-TAKE-PROFIT] {symbol}触发: "
                             f"Entry: ${position_state.entry_price:.2f} → Current: ${position_state.current_price:.2f} "
                             f"({price_change_pct*100:+.2f}%)")
                
                # NEW: 记录交易结束
                self.trade_logger.close_trade(
                    exit_price=position_state.current_price,
                    exit_time=algorithm.time,
                    algorithm=algorithm,
                    reason="止盈"
                )
                
                return PortfolioTarget(symbol, 0.0)
        
        return None
    
    def _report_risk_statistics(self, algorithm):
        """统计报告 + 交易统计"""
        if self.total_risk_checks % RISK_STATS_REPORT_INTERVAL == 0:
            active_positions = len([ps for ps in self.position_states.values() if ps.is_active])
            algorithm.log(f"[RISK-STATS] Checks: {self.total_risk_checks}, "
                         f"StopLoss: {self.stop_loss_triggered}, "
                         f"TakeProfit: {self.take_profit_triggered}, "
                         f"Active: {active_positions}, "
                         f"Created: {self.positions_created}, "
                         f"Closed: {self.positions_closed}")
            
            # NEW: 交易统计概览（修复USD单位）
            if self.trade_logger.total_trades > 0:
                win_rate = (self.trade_logger.winning_trades / self.trade_logger.total_trades) * 100
                win_rate_net = (self.trade_logger.winning_trades_net / self.trade_logger.total_trades) * 100
                algorithm.log(f"[TRADE-OVERVIEW] 完成交易: {self.trade_logger.total_trades}, "
                             f"毛胜率: {win_rate:.1f}%, 净胜率: {win_rate_net:.1f}%")
                algorithm.log(f"[TRADE-OVERVIEW] 毛PnL: {self.trade_logger.total_pnl_pct*100:+.2f}%, "
                             f"净PnL: ${self.trade_logger.total_pnl_absolute_net:+.2f}, "
                             f"费用: ${self.trade_logger.total_fees_paid:.2f}")
    
    def on_securities_changed(self, algorithm, changes):
        """处理证券变化"""
        for added in changes.added_securities:
            algorithm.log(f"[RISK-INIT] 开始跟踪 {added.symbol}")
                
        for removed in changes.removed_securities:
            symbol = removed.symbol
            if symbol in self.position_states:
                del self.position_states[symbol]
            algorithm.log(f"[RISK-CLEANUP] 停止跟踪 {symbol}")


class PositionState:
    """单个证券的位置状态"""
    def __init__(self):
        self.current_holdings = 0.0
        self.current_price = 0.0
        self.entry_price = 0.0
        self.entry_time = None
        self.direction = None  # "LONG", "SHORT", or None
        self.is_active = False